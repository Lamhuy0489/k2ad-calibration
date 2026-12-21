#!/usr/bin/env python3
"""Pilot: hiệu chỉnh ngưỡng không nhãn bằng weighted conformal, tỉ lệ mật độ ước lượng trên thống kê ảnh.
Giao thức cố định trong paper/prereg_wconf.md.

Dùng: python3 wconf.py <ds: mvtec|visa> <stage1_dir> <imgstats_normals.csv> <imgstats_defects.csv> <out_csv> [n_rep]
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATS = ["L_mean", "L_std", "L_p01", "L_p99", "R", "G", "B", "sat", "sharp", "noise", "grad", "cx", "cy",
         "border_L", "border_std"]
DETS = ["P1_wrn_max", "P2_dino_top1", "A_clscat_neg"]
ALPHAS = [0.05, 0.10]
WCLIP = 20.0


def key_from_path(ds, split, path):
    """Khóa ảnh khớp với cột img của scores.csv: train -> tên tệp; test -> '<thư mục lỗi|good|bad>/<tên tệp>'."""
    parts = path.replace("\\", "/").split("/")
    f = parts[-1]
    if split == "train":
        return f
    if ds == "mvtec":
        return f"{parts[-2]}/{f}"
    return f"{'bad' if parts[-2] == 'Anomaly' else 'good'}/{f}"


def load_stats(ds, normals, defects):
    S = pd.concat([pd.read_csv(normals), pd.read_csv(defects)], ignore_index=True)
    S = S[S.ds == ds].copy()
    S["key"] = [key_from_path(ds, sp, p) for sp, p in zip(S.split, S.img)]
    S = S.drop_duplicates(["cat", "split", "key"])
    return S


def wpval(cal_s, cal_w, s, w_s):
    """p-value có trọng số cho từng điểm test (vector hóa)."""
    o = np.argsort(cal_s)
    cs, cw = cal_s[o], cal_w[o]
    tail = np.concatenate([np.cumsum(cw[::-1])[::-1], [0.0]])  # tail[j] = Σ_{i>=j} w_i
    j = np.searchsorted(cs, s, side="left")  # số calib < s
    return (tail[j] + w_s) / (cw.sum() + w_s)


def pval(cal_s, s):
    return (1 + (cal_s[None, :] >= s[:, None]).sum(1)) / (len(cal_s) + 1)


def ratio_model(X0, X1):
    sc = StandardScaler().fit(np.vstack([X0, X1]))
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    m.fit(sc.transform(np.vstack([X0, X1])), np.r_[np.zeros(len(X0)), np.ones(len(X1))])
    return lambda X: np.clip(m.predict_proba(sc.transform(X))[:, 1], 1e-6, 1 - 1e-6)


def weights(prob_fn, Xcal, Xtest):
    pc, pt = prob_fn(Xcal), prob_fn(Xtest)
    wc, wt = pc / (1 - pc), pt / (1 - pt)
    z = wc.mean()
    return np.minimum(wc / z, WCLIP), np.minimum(wt / z, WCLIP)


def subsample_U(rng, U, mode):
    nor, dfc = U[U.label == 0], U[U.label == 1]
    if mode == "natural":
        return U
    if mode == "low":  # π ≈ 0.05
        k = max(1, int(round(0.05 / 0.95 * len(nor))))
        return pd.concat([nor, dfc.sample(min(k, len(dfc)), random_state=rng.integers(1 << 31))])
    # high: π ≈ 0.6, giữ mọi ảnh lỗi, bớt normal (≥ 5)
    k = max(5, int(round(len(dfc) * 0.4 / 0.6)))
    return pd.concat([nor.sample(min(k, len(nor)), random_state=rng.integers(1 << 31)), dfc])


def main(ds, d, normals, defects, out, n_rep=10):
    Sc = pd.read_csv(os.path.join(d, "scores.csv"), usecols=["cat", "split", "role", "img", "label"] + DETS)
    ST = load_stats(ds, normals, defects)
    rng = np.random.default_rng(12345)
    rows = []
    miss = 0
    for cat, gcat in Sc.groupby("cat"):
        st = ST[ST.cat == cat]
        tr = st[st.split == "train"].set_index("key")[FEATS]
        te = st[st.split == "test"].set_index("key")[FEATS]
        for k, g in gcat.groupby("split"):
            cal = g[g.role == "calib"]
            hold = g[g.role == "hold"]
            test = g[g.role == "test"]
            ok = test.img.isin(te.index)
            miss += int((~ok).sum())
            test = test[ok]
            used = set(cal.img) | set(hold.img)
            Xfit = tr.loc[[i for i in tr.index if i not in used]].to_numpy(np.float64)
            Xcal = tr.loc[cal.img].to_numpy(np.float64)
            for r in range(n_rep):
                # chia test thành U / E, phân tầng theo nhãn
                idxU = []
                for lab in (0, 1):
                    t = test[test.label == lab]
                    idxU += list(t.sample(frac=0.5, random_state=rng.integers(1 << 31)).index)
                U_all, E = test.loc[idxU], test.drop(index=idxU)
                En, Ed = E[E.label == 0], E[E.label == 1]
                for mode in ["natural", "low", "high"]:
                    U = subsample_U(rng, U_all, mode)
                    XU = te.loc[U.img].to_numpy(np.float64)
                    XE = te.loc[E.img].to_numpy(np.float64)
                    pimg = ratio_model(Xfit, XU)
                    wc_img, wE_img = weights(pimg, Xcal, XE)
                    ess = wc_img.sum() ** 2 / (wc_img ** 2).sum()
                    for det in DETS:
                        sc, sE, sU = cal[det].to_numpy(), E[det].to_numpy(), U[det].to_numpy()
                        # ablation: tỉ lệ mật độ chỉ từ điểm số (fit-score không có -> dùng hold làm nguồn)
                        psc = ratio_model(hold[det].to_numpy()[:, None], sU[:, None])
                        wc_s, wE_s = weights(psc, sc[:, None], sE[:, None])
                        Uno = U[U.label == 0][det].to_numpy()
                        shift = np.quantile(sU, 0.10) - np.quantile(sc, 0.10)
                        P = {"train": pval(sc, sE),
                             "tail": pval(sc + shift, sE),
                             "oracle": pval(Uno, sE) if len(Uno) else np.full(len(sE), np.nan),
                             "wimg": wpval(sc, wc_img, sE, wE_img),
                             "wscore": wpval(sc, wc_s, sE, wE_s)}
                        lab = E.label.to_numpy()
                        for meth, p in P.items():
                            for a in ALPHAS:
                                fl = p <= a + 1e-12
                                rows.append(dict(ds=ds, cat=cat, split=k, rep=r, mode=mode, det=det, method=meth,
                                                 alpha=a, fpr=fl[lab == 0].mean(), tpr=fl[lab == 1].mean(),
                                                 pi_U=float(U.label.mean()), n_U=len(U), ess=ess,
                                                 n_cal=len(sc), n_oracle=len(Uno)))
        print(f"{ds} {cat} xong", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out, index=False)
    print(f"thiếu thống kê ảnh cho {miss} dòng test (bỏ qua)")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*a[:5], **({"n_rep": int(a[5])} if len(a) > 5 else {}))
