#!/usr/bin/env python3
"""Cụm mẫu vật (specimen) trong train/good có gây thổi FPR trên test/good không? (paper/prereg_blocks.md). Chỉ CPU.

Bước 1: D[q, p, i] = khoảng cách từ patch p của ảnh q tới patch gần nhất của ảnh train i. Từ D suy ra điểm PatchCore
        (bank đầy đủ) cho MỌI cách chọn fit: s(q | fit) = pool_p min_{i in fit} D[q, p, i].
Bước 2: với mỗi cách chia, tính FPR/TPR conformal.
  split:  rand  hold = 20% ngẫu nhiên;           fit 60 / calib 20 ngẫu nhiên từ phần còn lại
          block hold = 20% liền nhau theo tên file; fit / calib như trên
          clust hold = 1 cụm k-means (k = 5);     fit / calib ngẫu nhiên 75/25 từ phần còn lại
  cv:     conformal chéo 5 phần (CV+): p = (1 + #{i: s(x_i|-b(i)) >= s(x|-b(i))})/(n+1); phần = rand | block | clust
"""
import argparse, os, time
import numpy as np
import torch
import run_stage1 as S1  # @local
import interv as IV  # @local

ALPHAS = (0.05, 0.10)


def dist_tensor(Fq, Ft, step):
    """Fq: Q,P,C; Ft: N,P,C -> D (Q,P,N) float32."""
    N, P, C = Ft.shape
    B = Ft.reshape(-1, C).float(); b2 = (B ** 2).sum(1)
    out = np.empty((len(Fq), P, N), np.float32)
    for i in range(0, len(Fq), step):
        q = Fq[i:i + step].float(); n = len(q); q = q.reshape(-1, C); q2 = (q ** 2).sum(1, keepdim=True)
        for j in range(0, N, 32):
            s = slice(j * P, min(N, j + 32) * P)
            d = torch.addmm(q2 + b2[None, s], q, B[s].T, alpha=-2).reshape(n, P, -1, P).amin(-1)
            out[i:i + n, :, j:j + 32] = d.clamp_min_(0).sqrt_().numpy()
    return out


def score(D, q, fit, k):
    T, f, out = torch.from_numpy(D), torch.as_tensor(np.asarray(fit)), []
    for i in np.asarray(q):
        m = T[int(i)].index_select(1, f).amin(1)
        out.append(float(m.max() if k == 1 else m.topk(k).values.mean()))
    return np.array(out, np.float32)


def rej(cal, s, a):
    cal = np.sort(cal)
    return ((1 + len(cal) - np.searchsorted(cal, s, side="left")) / (len(cal) + 1) <= a).mean()


def evaluate(D, n, lab, emb, k, reps, base):
    """D: (n train + n test) x P x n. lab: nhãn của ảnh test. emb: đặc trưng ảnh của train."""
    from sklearn.cluster import KMeans
    rows, tr, te = [], np.arange(n), n + np.arange(len(lab))
    good, bad = lab == 0, lab == 1
    for r in range(reps):
        rng = np.random.RandomState(1000 + r)
        cl = KMeans(5, n_init=5, random_state=r).fit_predict(emb)
        bl = ((np.arange(n) + rng.randint(n)) % n) * 5 // n           # 5 khối liền nhau (vòng tròn, lệch ngẫu nhiên)
        folds = dict(rand=rng.permutation(bl), block=bl, clust=cl)
        for name, f in folds.items():
            b = rng.randint(5) if name != "clust" else rng.choice(np.unique(f))
            hold = tr[f == b]; rest = rng.permutation(tr[f != b]); c = int(round(len(rest) * .25))
            cal, fit = rest[:c], rest[c:]
            sc, sh, st = (score(D, x, fit, k) for x in (cal, hold, te))
            for a in ALPHAS:
                rows.append(dict(base, kind="split", scheme=name, rep=r, alpha=a, n_cal=len(cal), fpr_hold=rej(sc, sh, a),
                                 fpr_test=rej(sc, st[good], a), tpr=rej(sc, st[bad], a)))
            ge = np.zeros(len(te))
            for b in np.unique(f):
                fit = tr[f != b]
                sc, st = np.sort(score(D, tr[f == b], fit, k)), score(D, te, fit, k)
                ge += len(sc) - np.searchsorted(sc, st, side="left")
            p = (1 + ge) / (n + 1)
            for a in ALPHAS:
                rows.append(dict(base, kind="cv", scheme=name, rep=r, alpha=a, n_cal=n, fpr_hold=np.nan,
                                 fpr_test=(p[good] <= a).mean(), tpr=(p[bad] <= a).mean()))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input"); ap.add_argument("--out", default="/kaggle/working/blocks")
    ap.add_argument("--ds", default="mvtec"); ap.add_argument("--cats", default="all"); ap.add_argument("--det", default="P2")
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    import pandas as pd
    os.makedirs(a.out, exist_ok=True); S1.LOG = open(os.path.join(a.out, "log.txt"), "a")
    items = [x for x in IV.datasets(a.data, a.ds.split(",")) if a.cats == "all" or x[1] in a.cats.split(",")]
    S1.log(vars(a), "threads", torch.get_num_threads(), [(x[1], len(x[2]), len(x[3])) for x in items])
    dino = S1.Dino("cpu", a.mock); models = [dino] + ([S1.WRN("cpu", a.mock)] if "P1" in a.det else [])
    rows, imgs = [], []
    for ds, cat, tr, te, va in items:
        t0 = time.time(); lab = np.array([t[2] for t in te]); n = len(tr)
        F = {key: v for key, v in IV.feats(np.concatenate([IV.load_u8(tr), IV.load_u8([t[0] for t in te])]), models, 32).items()}
        emb = F["f_patch"].float().mean(1); emb = (emb / emb.norm(dim=1, keepdim=True)).numpy()
        S1.log(ds, cat, f"đặc trưng {time.time() - t0:.0f}s")
        sim = emb @ emb[:n].T; sim[np.arange(n), np.arange(n)] = -1     # ảnh giống nhất trong train (trừ chính nó)
        nn, idx = 1 - sim.max(1), sim.argmax(1)
        names = [os.path.basename(p) for p in tr] + [f"{t[1]}/{os.path.basename(t[0])}" for t in te]
        loo = {}
        for det in a.det.split(","):
            X = F["f_wrn" if det == "P1" else "f_patch"]; k = 1 if det == "P1" else 3
            D = dist_tensor(X, X[:n], 1 if det == "P1" else 8)
            S1.log(ds, cat, det, f"D xong {time.time() - t0:.0f}s")
            D[np.arange(n), :, np.arange(n)] = np.inf
            loo[det] = np.concatenate([score(D, np.arange(i, min(i + 50, len(D))), np.arange(n), k) for i in range(0, len(D), 50)])
            rows += evaluate(D, n, lab, emb[:n], k, a.reps, dict(ds=ds, cat=cat, det=det))
            del D
        for i, nm in enumerate(names):
            imgs.append(dict(ds=ds, cat=cat, role="train" if i < n else "test", img=nm, label=0 if i < n else int(lab[i - n]),
                             nn_dist=nn[i], nn_idx=int(idx[i]), **{f"loo_{d}": loo[d][i] for d in loo}))
        pd.DataFrame(rows).to_csv(f"{a.out}/blocks.csv", index=False, float_format="%.5g")
        pd.DataFrame(imgs).to_csv(f"{a.out}/images.csv", index=False, float_format="%.6g")
        S1.log(ds, cat, f"xong {time.time() - t0:.0f}s")
    S1.log("XONG")


if __name__ == "__main__":
    main()
