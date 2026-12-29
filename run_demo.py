import os
import json
import csv
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Forward Physical Proxy Renderers (Competing Hypotheses)
# ---------------------------------------------------------------------------

def render_bevel_ring(params, H=128, W=128, noise=0.0, seed=None):
    """Hypothesis A (Geometry / Normal): Beveled frame or hollow ring reflection."""
    cx, cy, ow, oh, iw, ih, blur, base, peak = params
    yy, xx = np.mgrid[0:H, 0:W]
    outer = (np.abs(xx - cx) <= ow / 2.0) & (np.abs(yy - cy) <= oh / 2.0)
    inner = (np.abs(xx - cx) <= iw / 2.0) & (np.abs(yy - cy) <= ih / 2.0)
    ring = outer & (~inner)

    img = np.full((H, W), base, dtype=np.float32)
    img[ring] = peak
    img = gaussian_filter(img, sigma=max(float(blur), 1e-3))

    if noise > 0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0, noise, img.shape)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def render_albedo_blocks(params, H=128, W=128, n_blocks=3, noise=0.0, seed=None):
    """Hypothesis B (Material / Albedo): Flat reflective panel with dark ink blocks."""
    cx, cy, ow, oh, bw_ratio, bh_ratio, ink_val, blur, base, peak = params
    yy, xx = np.mgrid[0:H, 0:W]
    panel = (np.abs(xx - cx) <= ow / 2.0) & (np.abs(yy - cy) <= oh / 2.0)

    img = np.full((H, W), base, dtype=np.float32)
    img[panel] = peak

    # Place n_blocks vertically stacked high-absorption (dark ink) regions inside panel
    bw = ow * bw_ratio
    cell_h = oh / float(n_blocks)
    bh = cell_h * bh_ratio
    top_y = cy - oh / 2.0

    for k in range(n_blocks):
        by = top_y + (k + 0.5) * cell_h
        block = (np.abs(xx - cx) <= bw / 2.0) & (np.abs(yy - by) <= bh / 2.0)
        img[panel & block] = ink_val

    img = gaussian_filter(img, sigma=max(float(blur), 1e-3))

    if noise > 0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0, noise, img.shape)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Synthetic Scene Samplers
# ---------------------------------------------------------------------------

def random_bevel_params(H=128, W=128, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    ow = rng.uniform(0.40 * W, 0.66 * W)
    oh = rng.uniform(0.50 * H, 0.78 * H)
    iw = ow * rng.uniform(0.55, 0.72)
    ih = oh * rng.uniform(0.58, 0.74)
    cx = W / 2.0 + rng.uniform(-0.07 * W, 0.07 * W)
    cy = H / 2.0 + rng.uniform(-0.07 * H, 0.07 * H)
    blur = rng.uniform(1.2, 3.5)
    base = rng.uniform(0.10, 0.25)
    peak = rng.uniform(0.80, 1.00)
    return [float(v) for v in (cx, cy, ow, oh, iw, ih, blur, base, peak)]


def random_albedo_params(H=128, W=128, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    ow = rng.uniform(0.36 * W, 0.60 * W)
    oh = rng.uniform(0.60 * H, 0.86 * H)
    bw_ratio = rng.uniform(0.50, 0.72)
    bh_ratio = rng.uniform(0.52, 0.74)
    ink_val = rng.uniform(0.18, 0.42)
    cx = W / 2.0 + rng.uniform(-0.07 * W, 0.07 * W)
    cy = H / 2.0 + rng.uniform(-0.07 * H, 0.07 * H)
    blur = rng.uniform(1.5, 4.0)
    base = rng.uniform(0.10, 0.25)
    peak = rng.uniform(0.80, 1.00)
    return [float(v) for v in (cx, cy, ow, oh, bw_ratio, bh_ratio, ink_val, blur, base, peak)]


# ---------------------------------------------------------------------------
# Image Loading, Initialization & Verifiable Physics Loss
# ---------------------------------------------------------------------------

def load_gray(path, size=128):
    img = Image.open(path).convert("L").resize((size, size))
    return np.asarray(img, dtype=np.float32) / 255.0


def estimate_bbox(img):
    H, W = img.shape
    lo, hi = np.percentile(img, [20, 95])
    thr = max((lo + hi) / 2.0, float(lo) + 0.12)
    ys, xs = np.where(img > thr)
    if len(xs) < 12:
        return W / 2.0, H / 2.0, W * 0.50, H * 0.70, float(lo), float(hi)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    cx = float(x0 + x1) / 2.0
    cy = float(y0 + y1) / 2.0
    ow = max(float(x1 - x0 + 1), 12.0)
    oh = max(float(y1 - y0 + 1), 12.0)
    return cx, cy, ow, oh, float(lo), float(hi)


def physics_loss(pred, target, grad_weight=0.25):
    """Combined pixel MSE + spatial gradient MSE for structural fidelity."""
    mse = float(np.mean((pred - target) ** 2))
    gy_p, gx_p = np.gradient(pred)
    gy_t, gx_t = np.gradient(target)
    grad_mse = float(np.mean((gx_p - gx_t) ** 2 + (gy_p - gy_t) ** 2))
    return mse + grad_weight * grad_mse, mse


# ---------------------------------------------------------------------------
# Per-Hypothesis Solvers
# ---------------------------------------------------------------------------

def fit_bevel_ring(img):
    H, W = img.shape
    cx, cy, ow, oh, lo, hi = estimate_bbox(img)
    x0 = [cx, cy, ow, oh, ow * 0.62, oh * 0.65, 2.2, min(lo, 0.55), max(hi, 0.55)]
    bounds = [
        (0, W - 1), (0, H - 1),
        (10, W * 0.98), (10, H * 0.98),
        (2, W * 0.85), (2, H * 0.85),
        (0.4, 9.0), (0.0, 0.65), (0.35, 1.0),
    ]

    def obj(p):
        cx_, cy_, ow_, oh_, iw_, ih_, blur_, base_, peak_ = p
        if iw_ >= ow_ - 2 or ih_ >= oh_ - 2 or peak_ <= base_ + 0.05:
            return 1e6
        pred = render_bevel_ring(p, H, W, noise=0.0)
        tot, _ = physics_loss(pred, img)
        return tot

    res = minimize(
        obj, x0, method="Powell", bounds=bounds,
        options={"maxiter": 55, "xtol": 1e-2, "ftol": 1e-4},
    )
    p = [float(v) for v in res.x]
    pred = render_bevel_ring(p, H, W, noise=0.0)
    tot, mse = physics_loss(pred, img)
    return {
        "mechanism": "bevel_ring",
        "params": p,
        "pred": pred,
        "loss": tot,
        "mse": mse,
        "reward": -tot,
    }


def fit_albedo_blocks(img, n_blocks=3):
    H, W = img.shape
    cx, cy, ow, oh, lo, hi = estimate_bbox(img)
    mid = float(lo + (hi - lo) * 0.35)
    x0 = [cx, cy, ow, oh, 0.60, 0.62, mid, 2.5, min(lo, 0.55), max(hi, 0.55)]
    bounds = [
        (0, W - 1), (0, H - 1),
        (10, W * 0.98), (12, H * 0.98),
        (0.25, 0.88), (0.25, 0.88),
        (0.0, 0.75), (0.4, 9.0), (0.0, 0.65), (0.35, 1.0),
    ]

    def obj(p):
        _, _, _, _, _, _, ink_, _, base_, peak_ = p
        if peak_ <= base_ + 0.05 or ink_ >= peak_ - 0.03:
            return 1e6
        pred = render_albedo_blocks(p, H, W, n_blocks=n_blocks, noise=0.0)
        tot, _ = physics_loss(pred, img)
        return tot

    res = minimize(
        obj, x0, method="Powell", bounds=bounds,
        options={"maxiter": 55, "xtol": 1e-2, "ftol": 1e-4},
    )
    p = [float(v) for v in res.x]
    pred = render_albedo_blocks(p, H, W, n_blocks=n_blocks, noise=0.0)
    tot, mse = physics_loss(pred, img)
    return {
        "mechanism": "albedo_blocks",
        "params": p,
        "pred": pred,
        "loss": tot,
        "mse": mse,
        "reward": -tot,
    }


def verify_hypotheses(img, ambiguity_ratio=0.15):
    """Run competing physical hypotheses and rank by verifiable forward-render residual."""
    hyp_a = fit_bevel_ring(img)
    hyp_b = fit_albedo_blocks(img, n_blocks=3)
    ranked = sorted([hyp_a, hyp_b], key=lambda h: h["loss"])
    best, runner_up = ranked[0], ranked[1]

    rel_margin = (runner_up["loss"] - best["loss"]) / max(runner_up["loss"], 1e-8)
    ambiguous = bool(rel_margin < ambiguity_ratio)

    return {
        "best": best,
        "runner_up": runner_up,
        "hypotheses": {"bevel_ring": hyp_a, "albedo_blocks": hyp_b},
        "rel_margin": float(rel_margin),
        "ambiguous": ambiguous,
    }


def angle_from_offset(offset, d=100.0):
    return float(np.degrees(np.arctan2(offset, d)))


# ---------------------------------------------------------------------------
# Dataset Generation & Visualization
# ---------------------------------------------------------------------------

def make_dataset(out_dir, n=6, H=128, W=128, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta_all = []

    for i in range(n):
        mech = "bevel_ring" if (i % 2 == 0) else "albedo_blocks"
        if mech == "bevel_ring":
            p = random_bevel_params(H, W, rng)
            img = render_bevel_ring(p, H, W, noise=0.01, seed=seed + i)
        else:
            p = random_albedo_params(H, W, rng)
            img = render_albedo_blocks(p, H, W, n_blocks=3, noise=0.01, seed=seed + i)

        img_path = os.path.join(out_dir, f"scene_{i:03d}.png")
        Image.fromarray((img * 255).astype(np.uint8)).save(img_path)

        d = {"id": i, "mechanism": mech, "params": p, "H": H, "W": W}
        with open(os.path.join(out_dir, f"scene_{i:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
        meta_all.append(d)

    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_all, f, indent=2)

    print(f"Generated {n} mixed synthetic scenes (bevel_ring + albedo_blocks) in {out_dir}")


def save_verification_panel(img, ver, out_path, title="Multi-Hypothesis Verification"):
    hyp_a = ver["hypotheses"]["bevel_ring"]
    hyp_b = ver["hypotheses"]["albedo_blocks"]
    winner = ver["best"]["mechanism"]
    amb_tag = " [AMBIGUOUS -> need extra view]" if ver["ambiguous"] else ""

    fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title("Input")

    ax[1].imshow(hyp_a["pred"], cmap="gray")
    ax[1].set_title(f"Hyp A: Bevel Ring\nmse={hyp_a['mse']:.4f}")

    ax[2].imshow(np.abs(hyp_a["pred"] - img), cmap="magma")
    ax[2].set_title("Hyp A Abs Err")

    ax[3].imshow(hyp_b["pred"], cmap="gray")
    ax[3].set_title(f"Hyp B: Albedo Blocks\nmse={hyp_b['mse']:.4f}")

    ax[4].imshow(np.abs(hyp_b["pred"] - img), cmap="magma")
    ax[4].set_title("Hyp B Abs Err")

    for a in ax:
        a.axis("off")

    plt.suptitle(f"{title} | Winner: {winner} (margin={ver['rel_margin']:.2f}){amb_tag}")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()
    print("Saved figure:", out_path)


# ---------------------------------------------------------------------------
# Main Entry
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Inverse Render RL: Multi-hypothesis visual physics verification prototype"
    )
    ap.add_argument("--n", type=int, default=6, help="Number of synthetic benchmark scenes")
    ap.add_argument("--image", default=None, help="Path to a real photo for OOD multi-hypothesis verification")
    ap.add_argument("--size", type=int, default=128, help="Working resolution (default: 128)")
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    # Mode 1: Real OOD photo verification
    if args.image:
        img = load_gray(args.image, size=args.size)
        ver = verify_hypotheses(img)
        save_verification_panel(img, ver, "results/real_fit.png", "Real Image OOD Verification")
        print(json.dumps({
            "winner": ver["best"]["mechanism"],
            "ambiguous": ver["ambiguous"],
            "rel_margin": round(ver["rel_margin"], 4),
            "bevel_ring_mse": round(ver["hypotheses"]["bevel_ring"]["mse"], 5),
            "albedo_blocks_mse": round(ver["hypotheses"]["albedo_blocks"]["mse"], 5),
            "best_reward": round(ver["best"]["reward"], 5),
            "best_params": [round(v, 3) for v in ver["best"]["params"]],
        }, indent=2))
        return

    # Mode 2: Single synthetic showcase demo (albedo_blocks to demonstrate disambiguation)
    H = W = args.size
    rng = np.random.default_rng(7)
    gt = random_albedo_params(H, W, rng)
    demo_img = render_albedo_blocks(gt, H, W, n_blocks=3, noise=0.01, seed=7)
    demo_path = "results/_demo_input.png"
    Image.fromarray((demo_img * 255).astype(np.uint8)).save(demo_path)

    ver_demo = verify_hypotheses(load_gray(demo_path, size=H))
    save_verification_panel(
        load_gray(demo_path, size=H),
        ver_demo,
        "results/demo.png",
        "Synthetic Multi-Hypothesis Inverse Render",
    )
    print("Demo GT mechanism: albedo_blocks")
    print("Demo Winner:", ver_demo["best"]["mechanism"], f"MSE={ver_demo['best']['mse']:.5f}")

    # Mode 3: Mixed synthetic benchmark (L2 Geometry vs. Albedo decoupling)
    out_dir = "data/synth"
    make_dataset(out_dir, n=args.n, H=H, W=W, seed=42)

    rows = []
    for i in range(args.n):
        img_path = os.path.join(out_dir, f"scene_{i:03d}.png")
        meta_path = os.path.join(out_dir, f"scene_{i:03d}.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        gt_mech = meta["mechanism"]
        gt_p = np.array(meta["params"], dtype=float)
        img = load_gray(img_path, size=meta["H"])
        ver = verify_hypotheses(img)

        best = ver["best"]
        p = best["params"]
        mech_correct = int(best["mechanism"] == gt_mech)

        ow_err = abs(p[2] - gt_p[2])
        oh_err = abs(p[3] - gt_p[3])
        gx, gy = gt_p[0] - meta["W"] / 2.0, gt_p[1] - meta["H"] / 2.0
        fx, fy = p[0] - meta["W"] / 2.0, p[1] - meta["H"] / 2.0
        angle_err = (
            abs(angle_from_offset(fx) - angle_from_offset(gx))
            + abs(angle_from_offset(fy) - angle_from_offset(gy))
        )

        rows.append({
            "id": i,
            "gt_mechanism": gt_mech,
            "pred_mechanism": best["mechanism"],
            "mech_correct": mech_correct,
            "ambiguous": int(ver["ambiguous"]),
            "rel_margin": ver["rel_margin"],
            "mse": best["mse"],
            "reward": best["reward"],
            "ow_err": ow_err,
            "oh_err": oh_err,
            "angle_err_deg": angle_err,
        })

    csv_path = os.path.join("results", "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    numeric_keys = ["mech_correct", "ambiguous", "rel_margin", "mse", "reward", "ow_err", "oh_err", "angle_err_deg"]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in numeric_keys}
    summary["mechanism_acc"] = summary.pop("mech_correct")

    with open(os.path.join("results", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Benchmark summary:")
    print(json.dumps(summary, indent=2))
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()