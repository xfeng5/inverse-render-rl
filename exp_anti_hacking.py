import os
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Camera ISP & ISP-Invariant Metrics
# ---------------------------------------------------------------------------

def apply_camera_isp(linear_img, gamma=0.72, gain=1.08, offset=0.03):
    """Simulate nonlinear smartphone ISP (gamma + gain + tone compression)."""
    x = np.clip(linear_img * gain + offset, 0.0, 1.0)
    return np.clip(np.power(x, gamma), 0.0, 1.0).astype(np.float32)


def ncc_score(a, b, eps=1e-8):
    """Normalized Cross-Correlation: invariant to linear exposure/offset shifts."""
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)) + eps)
    return float(np.sum(a0 * b0) / denom)


def grad_cosine_sim(a, b, eps=1e-8):
    """Spatial gradient cosine similarity: robust to nonlinear ISP tone curves."""
    gya, gxa = np.gradient(a)
    gyb, gxb = np.gradient(b)
    dot = float(np.sum(gxa * gxb + gya * gyb))
    na = float(np.sqrt(np.sum(gxa * gxa + gya * gya)) + eps)
    nb = float(np.sqrt(np.sum(gxb * gxb + gyb * gyb)) + eps)
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# Forward Physical Renderer (Depth-Coupled Solar Shift)
# ---------------------------------------------------------------------------

def render_scene_at_sun_angle(
    cx0, cy0, ow, oh, bw_ratio, bh_ratio, ink_val,
    depth_m, blur, base, peak, sun_delta_deg=0.0,
    H=128, W=128, px_per_meter=140.0, noise=0.0, seed=None,
    use_isp=False,
):
    """
    Forward render a reflective panel with 3 dark ink blocks.
    When the Sun shifts by `sun_delta_deg` (e.g. +5 deg after ~20 min),
    the reflected light patch on the wall shifts laterally proportional to
    `depth_m * tan(sun_delta_deg)`.
    """
    shift_px = depth_m * np.tan(np.radians(sun_delta_deg)) * px_per_meter
    cx = cx0 + shift_px
    cy = cy0

    yy, xx = np.mgrid[0:H, 0:W]
    panel = (np.abs(xx - cx) <= ow / 2.0) & (np.abs(yy - cy) <= oh / 2.0)

    img = np.full((H, W), base, dtype=np.float32)
    img[panel] = peak

    bw = ow * bw_ratio
    cell_h = oh / 3.0
    bh = cell_h * bh_ratio
    top_y = cy - oh / 2.0
    for k in range(3):
        by = top_y + (k + 0.5) * cell_h
        block = (np.abs(xx - cx) <= bw / 2.0) & (np.abs(yy - by) <= bh / 2.0)
        img[panel & block] = ink_val

    img = gaussian_filter(img, sigma=max(float(blur), 1e-3))

    if use_isp:
        img = apply_camera_isp(img)

    if noise > 0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0, noise, img.shape)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def render_ghost_hacker_at_sun_angle(
    params, sun_delta_deg=0.0, H=128, W=128, px_per_meter=140.0
):
    """
    Physically WRONG 'Reward Hacking' decoy:
    Places a fake flat stencil very close to the wall (wrong depth_m = 0.22 m)
    with tuned 2D appearance + blur to hack single-frame t0 MSE, ignoring true 3D depth.
    """
    cx0, cy0, ow, oh, bw_ratio, bh_ratio, ink_val, blur, base, peak = params
    wrong_depth_m = 0.22
    return render_scene_at_sun_angle(
        cx0, cy0, ow, oh, bw_ratio, bh_ratio, ink_val,
        depth_m=wrong_depth_m, blur=blur, base=base, peak=peak,
        sun_delta_deg=sun_delta_deg, H=H, W=W, px_per_meter=px_per_meter,
        noise=0.0, use_isp=False,
    )


# ---------------------------------------------------------------------------
# Fit Reward Hacker on Frame t0 Only, Then Verify on Frame t1 (+20 min)
# ---------------------------------------------------------------------------

def fit_hacker_on_t0(obs_t0):
    """Optimize the physically wrong close-stencil model to overfit Frame t0 JPG."""
    H, W = obs_t0.shape
    lo = float(np.percentile(obs_t0, 15))
    hi = float(np.percentile(obs_t0, 96))
    mid = float(lo + 0.30 * (hi - lo))
    x0 = np.array([54.0, 64.0, 46.0, 86.0, 0.62, 0.62, mid, 2.2, lo, hi], dtype=float)
    lo_b = np.array([20, 20, 20, 40, 0.30, 0.30, 0.05, 0.5, 0.0, 0.50], dtype=float)
    hi_b = np.array([W - 20, H - 20, 90, 115, 0.85, 0.85, 0.85, 6.0, 0.65, 1.0], dtype=float)

    def obj(p):
        p_clip = np.clip(p, lo_b, hi_b)
        pred = render_ghost_hacker_at_sun_angle(p_clip, sun_delta_deg=0.0, H=H, W=W)
        return float(np.mean((pred - obs_t0) ** 2))

    res = minimize(
        obj, x0, method="Nelder-Mead",
        options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-6},
    )
    return [float(v) for v in np.clip(res.x, lo_b, hi_b)]


def main():
    os.makedirs("results", exist_ok=True)
    H = W = 128

    # Ground truth: reflective calligraphy frame 1.6 m away, observed through nonlinear smartphone ISP
    gt = dict(
        cx0=54.0, cy0=64.0, ow=46.0, oh=86.0,
        bw_ratio=0.62, bh_ratio=0.62, ink_val=0.24,
        depth_m=1.60, blur=2.2, base=0.14, peak=0.92,
    )
    delta_sun_deg = 5.0  # ~20 minutes later

    obs_t0 = render_scene_at_sun_angle(**gt, sun_delta_deg=0.0, H=H, W=W, noise=0.008, seed=10, use_isp=True)
    obs_t1 = render_scene_at_sun_angle(**gt, sun_delta_deg=delta_sun_deg, H=H, W=W, noise=0.008, seed=11, use_isp=True)

    # Hypothesis 1: True 3D physical model (linear renderer without knowing smartphone ISP curve)
    true_t0 = render_scene_at_sun_angle(**gt, sun_delta_deg=0.0, H=H, W=W, use_isp=False)
    true_t1 = render_scene_at_sun_angle(**gt, sun_delta_deg=delta_sun_deg, H=H, W=W, use_isp=False)

    # Hypothesis 2: Reward-hacking ghost model (wrong depth 0.22 m, overfitted to JPG Frame t0)
    hacker_params = fit_hacker_on_t0(obs_t0)
    hack_t0 = render_ghost_hacker_at_sun_angle(hacker_params, sun_delta_deg=0.0, H=H, W=W)
    hack_t1 = render_ghost_hacker_at_sun_angle(hacker_params, sun_delta_deg=delta_sun_deg, H=H, W=W)

    # Metrics
    true_t0_mse = float(np.mean((true_t0 - obs_t0) ** 2))
    hack_t0_mse = float(np.mean((hack_t0 - obs_t0) ** 2))
    true_t1_mse = float(np.mean((true_t1 - obs_t1) ** 2))
    hack_t1_mse = float(np.mean((hack_t1 - obs_t1) ** 2))

    # ISP-invariant counterfactual reward (t0 + t1 NCC & gradient cosine)
    true_cf_ncc = 0.5 * (ncc_score(true_t0, obs_t0) + ncc_score(true_t1, obs_t1))
    hack_cf_ncc = 0.5 * (ncc_score(hack_t0, obs_t0) + ncc_score(hack_t1, obs_t1))
    true_grad_t1 = grad_cosine_sim(true_t1, obs_t1)
    hack_grad_t1 = grad_cosine_sim(hack_t1, obs_t1)

    # Save 2x4 publication-ready figure
    fig, ax = plt.subplots(2, 4, figsize=(13.5, 6.8))

    # Row 1: Frame t0 (Single-View Illusion)
    ax[0, 0].imshow(obs_t0, cmap="gray", vmin=0, vmax=1)
    ax[0, 0].set_title("Obs t0 (Phone ISP JPG)")

    ax[0, 1].imshow(true_t0, cmap="gray", vmin=0, vmax=1)
    ax[0, 1].set_title(f"True 3D Physics (t0)\nMSE={true_t0_mse:.4f} (ISP gap)")

    ax[0, 2].imshow(hack_t0, cmap="gray", vmin=0, vmax=1)
    ax[0, 2].set_title(f"Reward Hacker (t0)\nMSE={hack_t0_mse:.4f} [FOOLS MSE!]")

    ax[0, 3].imshow(np.abs(hack_t0 - obs_t0), cmap="magma", vmin=0, vmax=0.6)
    ax[0, 3].set_title("Hacker t0 Abs Err\n(Looks nearly perfect)")

    # Row 2: Frame t1 (+20 min Counterfactual Check)
    ax[1, 0].imshow(obs_t1, cmap="gray", vmin=0, vmax=1)
    ax[1, 0].set_title("Obs t1 (+20 min, Sun +5°)")

    ax[1, 1].imshow(true_t1, cmap="gray", vmin=0, vmax=1)
    ax[1, 1].set_title(f"True 3D Physics (t1)\nNCC={ncc_score(true_t1, obs_t1):.3f} | Grad={true_grad_t1:.3f}")

    ax[1, 2].imshow(hack_t1, cmap="gray", vmin=0, vmax=1)
    ax[1, 2].set_title(f"Reward Hacker (t1)\nMSE={hack_t1_mse:.4f} [EXPOSED!]")

    ax[1, 3].imshow(np.abs(hack_t1 - obs_t1), cmap="magma", vmin=0, vmax=0.6)
    ax[1, 3].set_title(f"Hacker t1 Abs Err\nGrad={hack_grad_t1:.3f} (Fails shift)")

    for r in range(2):
        for c in range(4):
            ax[r, c].axis("off")

    plt.suptitle(
        "Anti-Reward-Hacking Demo: Single-Frame MSE Gets Fooled by Wrong Depth + ISP,\n"
        "While +20 min Counterfactual + ISP-Invariant Metrics Expose the Fake Immediately",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_fig = "results/anti_hacking_demo.png"
    plt.savefig(out_fig, dpi=160)
    plt.close()

    summary = {
        "single_frame_t0_mse": {
            "true_3d_physics": round(true_t0_mse, 5),
            "reward_hacker_wrong_depth": round(hack_t0_mse, 5),
            "naive_mse_winner": "reward_hacker_wrong_depth" if hack_t0_mse < true_t0_mse else "true_3d_physics",
        },
        "counterfactual_t1_plus_20min": {
            "true_3d_physics_mse": round(true_t1_mse, 5),
            "reward_hacker_mse": round(hack_t1_mse, 5),
            "true_3d_physics_ncc_avg": round(true_cf_ncc, 4),
            "reward_hacker_ncc_avg": round(hack_cf_ncc, 4),
            "true_3d_physics_grad_t1": round(true_grad_t1, 4),
            "reward_hacker_grad_t1": round(hack_grad_t1, 4),
            "counterfactual_winner": "true_3d_physics" if true_cf_ncc > hack_cf_ncc else "reward_hacker_wrong_depth",
        },
    }

    out_json = "results/anti_hacking_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved figure:", out_fig)
    print("Saved summary:", out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()