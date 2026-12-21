#!/usr/bin/env python3
"""Thống kê ảnh mức thấp cho mọi ảnh normal (train/good và test/good) của MVTec AD và VisA.

Mục đích: tìm nguyên nhân vật lý của việc test/good của MVTec AD không exchangeable với train/good.
Không dùng mô hình; chạy CPU. Dùng: python3 image_stats.py <out_csv> [mock_root]
"""
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

MV_CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
           "tile", "toothbrush", "transistor", "wood", "zipper"]


def stats(path):
    im = Image.open(path)
    W, H, mode = im.width, im.height, im.mode
    im = im.convert("RGB")
    s = 512 / max(W, H)
    if s < 1:
        im = im.resize((round(W * s), round(H * s)), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    L = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    lap = ndimage.laplace(L)
    noise = L - ndimage.median_filter(L, size=3)
    gy, gx = np.gradient(L)
    g = np.hypot(gx, gy)
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    gs = g.sum() + 1e-9
    # Nền: viền 5% của ảnh
    b = max(2, int(0.05 * min(L.shape)))
    border = np.concatenate([L[:b].ravel(), L[-b:].ravel(), L[:, :b].ravel(), L[:, -b:].ravel()])
    return dict(W=W, H=H, mode=mode, bytes=os.path.getsize(path),
                L_mean=L.mean(), L_std=L.std(), L_p01=np.quantile(L, 0.01), L_p99=np.quantile(L, 0.99),
                R=x[..., 0].mean(), G=x[..., 1].mean(), B=x[..., 2].mean(), sat=sat.mean(),
                sharp=lap.var(), noise=noise.std(), grad=g.mean(),
                cx=(g * xx).sum() / gs / L.shape[1], cy=(g * yy).sum() / gs / L.shape[0],
                border_L=border.mean(), border_std=border.std())


DEFECTS_ONLY = False  # True: chỉ ảnh lỗi trong test (bổ sung cho lần chạy chỉ có ảnh normal)


MPDD_CATS = ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]


def mvtec_items(base, ds="mvtec", anchor="bottle", cats=MV_CATS):
    hits = glob.glob(os.path.join(base, "**", anchor, "train", "good"), recursive=True)
    root = os.path.dirname(os.path.dirname(os.path.dirname(sorted(hits, key=len)[0])))
    for c in cats:
        if DEFECTS_ONLY:
            for d in sorted(os.listdir(os.path.join(root, c, "test"))):
                if d != "good":
                    for f in sorted(glob.glob(os.path.join(root, c, "test", d, "*.png"))):
                        yield ds, c, "test", f
            continue
        for split in ["train", "test"]:
            for f in sorted(glob.glob(os.path.join(root, c, split, "good", "*.png"))):
                yield ds, c, split, f


def visa_items(base):
    metas = [m for m in glob.glob(os.path.join(base, "**", "meta.json"), recursive=True)
             if os.path.isdir(os.path.join(os.path.dirname(m), "candle"))]
    root = os.path.dirname(sorted(metas, key=len)[0])
    meta = json.load(open(os.path.join(root, "meta.json")))
    for split in ["train", "test"]:
        for c, items in meta[split].items():
            for it in items:
                if (int(it.get("anomaly", 0)) == 1) == DEFECTS_ONLY and (split == "test" or not DEFECTS_ONLY):
                    yield "visa", c, split, os.path.join(root, it["img_path"])


def mpdd_items(base):
    """MPDD: định dạng như MVTec AD; chạy cả ảnh normal và ảnh lỗi trong một lượt."""
    global DEFECTS_ONLY
    old = DEFECTS_ONLY
    for flag in (False, True):
        DEFECTS_ONLY = flag
        yield from mvtec_items(base, "mpdd", "bracket_black", MPDD_CATS)
    DEFECTS_ONLY = old


GENS = None  # None = MVTec + VisA


def main(out, base="/kaggle/input"):
    import csv
    t0, n = time.time(), 0
    with open(out, "w", newline="") as fh:
        w = None
        for gen in (GENS or [mvtec_items, visa_items]):
            try:
                items = list(gen(base))
            except (IndexError, FileNotFoundError) as e:
                print("bỏ qua", gen.__name__, e, flush=True); continue
            print(gen.__name__, len(items), "ảnh", flush=True)
            for ds, c, split, f in items:
                try:
                    r = dict(ds=ds, cat=c, split=split, img=os.path.relpath(f, base), **stats(f))
                except Exception as e:  # ảnh hỏng: ghi lại, không dừng
                    print("lỗi", f, e, flush=True); continue
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(r)); w.writeheader()
                w.writerow(r); n += 1
                if n % 1000 == 0:
                    print(f"{n} ảnh, {time.time() - t0:.0f}s", flush=True)
    print(f"XONG {n} ảnh trong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if "--mpdd" in sys.argv:
        GENS = [mpdd_items]
        sys.argv.remove("--mpdd")
    if "--defects-only" in sys.argv:
        DEFECTS_ONLY = True
        sys.argv.remove("--defects-only")
    if len(sys.argv) > 2:
        main(sys.argv[1], sys.argv[2])
    elif os.path.isdir("/kaggle/input"):
        os.makedirs("/kaggle/working/imgstats", exist_ok=True)
        main("/kaggle/working/imgstats/" + ("image_stats_mpdd.csv" if GENS else
                                            "image_stats_defects.csv" if DEFECTS_ONLY else "image_stats.csv"))
    else:
        main(sys.argv[1])
