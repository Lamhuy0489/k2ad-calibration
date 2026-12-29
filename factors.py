#!/usr/bin/env python3
"""Phân rã nguyên nhân thổi FPR: độ nét/tương phản (G), ánh sáng không đều (L), góc và tỷ lệ (R). paper/prereg_factors.md

  raw   ảnh gốc
  G     test ánh xạ độ lợi từng dải tần và từng kênh về train/good (ảnh good: cross-fit 2 nửa); dải thấp nhất khớp mean/std
  Gplac giả dược của G: hold ánh xạ bằng độ lợi ước lượng từ một mẫu train ngẫu nhiên cỡ bằng test/good
  L     mọi ảnh (fit, calib, hold, test) bỏ nền sáng: x - blur(x, sigma=32) + trung bình kênh của train
  R     bank thêm 8 biến thể hình học của mỗi ảnh fit (xoay 90/180/270, lật, xoay +-15 độ, phóng 1.15 / 0.87); ảnh truy vấn giữ nguyên
  all   L, rồi G, với bank của R
L, R xử lý calib/hold/test như nhau nên conformal vẫn đúng nếu dữ liệu đổi chỗ được. Bank đầy đủ, 10 lần chia như giai đoạn 1.
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn.functional as F
import run_stage1 as S1  # @local
import interv as IV  # @local

SIG = (1, 2, 4, 8, 16)
AUG = [("r90",), ("r180",), ("r270",), ("flip",), ("aff", 15, 1.), ("aff", -15, 1.), ("aff", 0, 1.15), ("aff", 0, .87)]


def blur(X, s):
    r = int(3 * s); k = torch.exp(-torch.arange(-r, r + 1, device=X.device).float() ** 2 / (2 * s * s)); k = (k / k.sum())
    k = k[None, None].repeat(X.shape[1], 1, 1)
    X = F.conv1d(F.pad(X, (r, r, 0, 0), mode="reflect").transpose(1, 2).flatten(0, 1), k, groups=k.shape[0]).unflatten(0, (len(X), -1)).transpose(1, 2)
    X = X.permute(0, 1, 3, 2)
    X = F.conv1d(F.pad(X, (r, r, 0, 0), mode="reflect").transpose(1, 2).flatten(0, 1), k, groups=k.shape[0]).unflatten(0, (len(X), -1)).transpose(1, 2)
    return X.permute(0, 1, 3, 2)


def bands(X):
    out, cur = [], X
    for s in SIG:
        b = blur(X, s); out.append(cur - b); cur = b
    return out, cur


def on(X, fn, dev, bs=32):
    """Áp fn lên ảnh uint8/float (N,H,W,3) theo lô, trả về float32 (N,H,W,3)."""
    o = [fn(torch.from_numpy(X[i:i + bs].astype(np.float32)).to(dev).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).cpu().numpy() for i in range(0, len(X), bs)]
    return np.concatenate(o)


def band_stats(X, dev, bs=32):
    """mean/std kênh của dải thấp nhất và rms từng dải, gộp trên cả tập."""
    e, m1, m2, n = 0, 0, 0, 0
    for i in range(0, len(X), bs):
        B, lo = bands(torch.from_numpy(X[i:i + bs].astype(np.float32)).to(dev).permute(0, 3, 1, 2)); k = len(lo)
        e = e + k * torch.stack([(b ** 2).mean((0, 2, 3)) for b in B]); m1 = m1 + k * lo.mean((0, 2, 3)); m2 = m2 + k * (lo ** 2).mean((0, 2, 3)); n += k
    m = m1 / n
    return (e / n).sqrt(), m, (m2 / n - m ** 2).clamp_min(1e-6).sqrt()


def gain_fn(src, dst):
    g = ((dst[0] + 1e-3) / (src[0] + 1e-3)).clamp(.5, 2)
    c = lambda v: v[None, :, None, None]
    def fn(X):
        B, lo = bands(X); Y = (lo - c(src[1])) / c(src[2]) * c(dst[2]) + c(dst[1])
        for j, b in enumerate(B):
            Y = Y + b * c(g[j])
        return Y.clamp(0, 255)
    return fn, g


def geo(X, a):
    if a[0] == "flip": return X.flip(-1)
    if a[0] != "aff": return torch.rot90(X, {"r90": 1, "r180": 2, "r270": 3}[a[0]], (2, 3))
    t, z = np.deg2rad(a[1]), a[2]
    M = torch.tensor([[np.cos(t) / z, -np.sin(t) / z, 0], [np.sin(t) / z, np.cos(t) / z, 0]], dtype=torch.float32, device=X.device)[None].repeat(len(X), 1, 1)
    return F.grid_sample(X, F.affine_grid(M, X.shape, align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)


def dist(Fq, Ft, dev, nq=4, nt=64):
    """D (Q,P,N): patch p của ảnh q tới patch gần nhất của ảnh train i."""
    dt = torch.float16 if str(dev).startswith("cuda") else torch.float32
    N, P, C = Ft.shape; out = np.empty((len(Fq), P, N), np.float32)
    for j in range(0, N, nt):
        B = Ft[j:j + nt].to(dev, dt).reshape(-1, C); b2 = (B.float() ** 2).sum(1)
        for i in range(0, len(Fq), nq):
            q = Fq[i:i + nq].to(dev, dt); n = len(q); q = q.reshape(-1, C)
            d = ((q.float() ** 2).sum(1, keepdim=True) + b2 - 2 * (q @ B.T).float()).reshape(n, P, -1, P).amin(-1)
            out[i:i + n, :, j:j + nt] = d.clamp_min_(0).sqrt_().cpu().numpy()
    return out


def score(D, q, fit, k, dev):
    f, a, b = torch.as_tensor(np.asarray(fit)), [], []
    for i in q:
        m = torch.from_numpy(D[int(i)]).index_select(1, f).amin(1)
        a.append(float(m.max() if k == 1 else m.topk(k).values.mean())); b.append(float(m.median()))
    return np.array(a), np.array(b)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input"); ap.add_argument("--out", default="/kaggle/working/factors")
    ap.add_argument("--ds", default="mvtec"); ap.add_argument("--cats", default="all"); ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    import pandas as pd
    os.makedirs(a.out, exist_ok=True); S1.LOG = open(os.path.join(a.out, "log.txt"), "a")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = [x for x in IV.datasets(a.data, a.ds.split(",")) if a.cats == "all" or x[1] in a.cats.split(",")]
    S1.log(vars(a), dev, len(items)); models = [S1.Dino(dev, a.mock), S1.WRN(dev, a.mock)]
    DET, rows, gains, T0 = [("P1", "f_wrn", 1), ("P2", "f_patch", 3)], [], [], time.time()
    ft = lambda X: IV.feats(X, models, 32)
    for ds, cat, tr, te, _ in items:
        t0 = time.time(); Xtr, Xte = IV.load_u8(tr), IV.load_u8([t[0] for t in te]); n, m = len(tr), len(te)
        lab = np.array([t[2] for t in te]); good = np.where(lab == 0)[0]; rng = np.random.RandomState(12345)
        half = rng.permutation(good); h1, h2 = half[:len(half) // 2], half[len(half) // 2:]
        sub = rng.permutation(n)[:min(len(good), n // 2)]

        def G(Xt, Xs, arm):
            st = band_stats(Xs, dev); f, g = gain_fn(band_stats(Xt[good], dev), st); Y = on(Xt, f, dev)
            Y[h1] = on(Xt[h1], gain_fn(band_stats(Xt[h2], dev), st)[0], dev); Y[h2] = on(Xt[h2], gain_fn(band_stats(Xt[h1], dev), st)[0], dev)
            gains.append(dict(ds=ds, cat=cat, arm=arm, **{f"g{s}_{c}": float(g[i, j]) for i, s in enumerate(SIG) for j, c in enumerate("RGB")}))
            return Y
        mu = torch.from_numpy(Xtr.reshape(-1, 3).mean(0).astype(np.float32)).to(dev)[None, :, None, None]
        flat = lambda X: on(X, lambda x: (x - blur(x, 32) + mu).clamp(0, 255), dev)
        Ltr, Lte = flat(Xtr), flat(Xte)
        f_pl = gain_fn(band_stats(Xtr[sub], dev), band_stats(Xtr, dev))[0]
        Q = {"raw": np.concatenate([Xtr, Xte]).astype(np.float32), "G": G(Xte, Xtr, "G"), "Gplac": on(Xtr, f_pl, dev),
             "L": np.concatenate([Ltr, Lte]), "all": np.concatenate([Ltr, G(Lte, Ltr, "all")])}
        FQ = {k: ft(v) for k, v in Q.items()}; del Q
        D = {}
        for det, key, k in DET:
            br, bl = FQ["raw"][key][:n], FQ["L"][key][:n]
            for arm, b in [("raw", br), ("G", br), ("Gplac", br), ("L", bl), ("all", bl)]:
                D[arm, det] = dist(FQ[arm][key], b, dev)
            D["R", det] = D["raw", det].copy()
        for g in AUG:
            for arm, X, qa in [("R", Xtr, "raw"), ("all", Ltr, "all")]:
                fb = ft(on(X, lambda x: geo(x, g), dev))
                for det, key, k in DET:
                    np.minimum(D[arm, det], dist(FQ[qa][key], fb[key], dev), out=D[arm, det])
                del fb
        del FQ
        S1.log(ds, cat, f"D xong {time.time() - t0:.0f}s")
        names = [(os.path.basename(p), "good", 0) for p in tr] + [(f"{t[1]}/{os.path.basename(t[0])}", t[1], t[2]) for t in te]
        for s, sp in enumerate(S1.make_splits(n, a.K, 0)):
            for arm in ("raw", "G", "Gplac", "L", "R", "all"):
                T = [("test", np.arange(m) + (0 if arm == "G" else n))] if arm != "Gplac" else []
                if arm != "G": T += [("hold", sp["hold"])] + ([("calib", sp["calib"])] if arm != "Gplac" else [])
                for role, q in T:
                    r = {det: score(D[arm, det], q, sp["fit"], k, dev) for det, _, k in DET}
                    off = n if arm == "G" else 0
                    for j, i in enumerate(q):
                        rows.append((ds, cat, s, arm, role) + names[int(i) + off] + (r["P1"][0][j], r["P2"][0][j], r["P1"][1][j], r["P2"][1][j]))
        del D
        pd.DataFrame(rows, columns="ds cat split arm role img defect label P1 P2 P1med P2med".split()).to_csv(f"{a.out}/factors.csv.gz", index=False, float_format="%.6g")
        pd.DataFrame(gains).to_csv(f"{a.out}/gains.csv", index=False, float_format="%.4g")
        S1.log(ds, cat, f"xong {time.time() - t0:.0f}s (tổng {time.time() - T0:.0f}s)")
    S1.log("XONG")


if __name__ == "__main__":
    main()
