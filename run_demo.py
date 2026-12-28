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


def render_ring(params, H=128, W=128, noise=0.0, seed=None):
    cx, cy, ow, oh, iw, ih, blur, base = params
    yy, xx = np.mgrid[0:H, 0:W]
    outer = (np.abs(xx - cx) <= ow / 2.0) & (np.abs(yy - cy) <= oh / 2.0)
    inner = (np.abs(xx - cx) <= iw / 2.0) & (np.abs(yy - cy) <= ih / 2.0)
    ring = outer & (~inner)

    img = np.full((H, W), base, dtype=np.float32)
    img[ring] = 1.0
    img = gaussian_filter(img, sigma=max(float(blur), 1e-3))

    if noise > 0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0, noise, img.shape)

    return np.clip(img, 0, 1).astype(np.float32)


def random_params(H=128, W=128, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    ow = rng.uniform(0.42 * W, 0.68 * W)
    oh = rng.uniform(0.48 * H, 0.72 * H)
    iw = ow * rng.uniform(0.58, 0.72)
    ih = oh * rng.uniform(0.58, 0.72)

    cx = W / 2.0 + rng.uniform(-0.06 * W, 0.06 * W)
    cy = H / 2.0 + rng.uniform(-0.06 * H, 0.06 * H)

    blur = rng.uniform(1.2, 3.5)
    base = rng.uniform(0.10, 0.22)

    return [
        float(cx), float(cy),
        float(ow), float(oh),
        float(iw), float(ih),
        float(blur), float(base)
    ]


def load_gray(path, size=128):
    img = Image.open(path).convert("L").resize((size, size))
    return np.asarray(img, dtype=np.float32) / 255.0


def initial_guess(img):
    H, W = img.shape
    lo, hi = np.percentile(img, [20, 95])
    thr = max((lo + hi) / 2.0, 0.35)
    mask = img > thr
    ys, xs = np.where(mask)

    if len(xs) < 10:
        return [W / 2.0, H / 2.0, W * 0.6, H * 0.7, W * 0.4, H * 0.45, 2.0, 0.15]

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    ow = max(float(x1 - x0 + 1), 10.0)
    oh = max(float(y1 - y0 + 1), 10.0)

    iw = ow * 0.65
    ih = oh * 0.65

    return [
        float(cx), float(cy),
        ow, oh, iw, ih,
        2.0, float(np.percentile(img, 20))
    ]


def loss(p, img):
    H, W = img.shape
    cx, cy, ow, oh, iw, ih, blur, base = p

    if not (0 <= cx < W and 0 <= cy < H):
        return 1e6
    if ow < 8 or oh < 8 or iw < 2 or ih < 2:
        return 1e6
    if iw >= ow - 1 or ih >= oh - 1:
        return 1e6
    if blur < 0.1 or blur > 10 or base < 0 or base > 0.6:
        return 1e6

    pred = render_ring([cx, cy, ow, oh, iw, ih, blur, base], H, W, noise=0.0)
    return float(np.mean((pred - img) ** 2))


def fit_image(path, size=128):
    img = load_gray(path, size)
    H, W = img.shape
    x0 = initial_guess(img)

    bounds = [
        (0, W - 1), (0, H - 1),
        (8, W * 0.98), (8, H * 0.98),
        (2, W * 0.75), (2, H * 0.75),
        (0.3, 8), (0, 0.55),
    ]

    res = minimize(
        loss, x0, args=(img,),
        method="Powell", bounds=bounds,
        options={"maxiter": 60, "xtol": 1e-2, "ftol": 1e-4}
    )

    p = [float(v) for v in res.x]
    pred = render_ring(p, H, W, noise=0.0)
    mse = float(np.mean((pred - img) ** 2))
    return p, img, pred, mse


def angle_from_offset(offset, d=100.0):
    return float(np.degrees(np.arctan2(offset, d)))


def make_dataset(out_dir, n=5, H=128, W=128, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta_all = []

    for i in range(n):
        p = random_params(H, W, rng)
        img = render_ring(p, H, W, noise=0.01, seed=seed + i)

        img_path = os.path.join(out_dir, f"scene_{i:03d}.png")
        Image.fromarray((img * 255).astype(np.uint8)).save(img_path)

        d = {"id": i, "params": p, "H": H, "W": W}
        with open(os.path.join(out_dir, f"scene_{i:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
        meta_all.append(d)

    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_all, f, indent=2)

    print(f"Generated {n} synthetic scenes in {out_dir}")


def save_triptych(img, pred, mse, out_path, title="demo"):
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title("input")
    ax[1].imshow(pred, cmap="gray")
    ax[1].set_title("re-render")
    ax[2].imshow(np.abs(pred - img), cmap="magma")
    ax[2].set_title(f"abs err mse={mse:.4f}")

    for a in ax:
        a.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()
    print("Saved figure:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--image", default=None)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    if args.image:
        p, img, pred, mse = fit_image(args.image)
        save_triptych(img, pred, mse, "results/real_fit.png", "real image fit")
        print("Fit params:", p)
        print("MSE:", mse)
        return

    H = W = 128
    rng = np.random.default_rng(7)
    gt = random_params(H, W, rng)
    demo_img = render_ring(gt, H, W, noise=0.01, seed=7)

    demo_path = "results/_demo_input.png"
    Image.fromarray((demo_img * 255).astype(np.uint8)).save(demo_path)

    p, img, pred, mse = fit_image(demo_path)
    save_triptych(img, pred, mse, "results/demo.png", "synthetic ring inverse render")

    print("Demo GT params:", gt)
    print("Demo fit params:", p)
    print("Demo MSE:", mse)

    out_dir = "data/synth"
    make_dataset(out_dir, n=args.n, seed=42)

    rows = []
    for i in range(args.n):
        img_path = os.path.join(out_dir, f"scene_{i:03d}.png")
        meta_path = os.path.join(out_dir, f"scene_{i:03d}.json")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        gt = np.array(meta["params"], dtype=float)
        W = meta["W"]
        H = meta["H"]

        p, img, pred, mse = fit_image(img_path, size=H)

        ow_err = abs(p[2] - gt[2])
        oh_err = abs(p[3] - gt[3])
        iw_err = abs(p[4] - gt[4])
        ih_err = abs(p[5] - gt[5])
        blur_err = abs(p[6] - gt[6])

        gx = gt[0] - W / 2.0
        gy = gt[1] - H / 2.0
        fx = p[0] - W / 2.0
        fy = p[1] - H / 2.0

        angle_err = (
            abs(angle_from_offset(fx) - angle_from_offset(gx))
            + abs(angle_from_offset(fy) - angle_from_offset(gy))
        )

        rows.append({
            "id": i,
            "mse": mse,
            "ow_err": ow_err,
            "oh_err": oh_err,
            "iw_err": iw_err,
            "ih_err": ih_err,
            "blur_err": blur_err,
            "angle_err_deg": angle_err,
        })

    csv_path = os.path.join("results", "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        k: float(np.mean([r[k] for r in rows]))
        for k in rows[0] if k != "id"
    }

    with open(os.path.join("results", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Benchmark summary:")
    print(json.dumps(summary, indent=2))
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()