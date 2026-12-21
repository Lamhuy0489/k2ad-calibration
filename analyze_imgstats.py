#!/usr/bin/env python3
"""Phân tích thống kê ảnh: train/good vs test/good khác nhau ở đâu, MVTec AD so với VisA.

Dùng: python3 analyze_imgstats.py <image_stats.csv[,more.csv]> <out_dir> <ds=calib_dir> [<ds=calib_dir> ...]
  ví dụ: ... results/imgstats/image_stats.csv results/imgstats mvtec=results/calib visa=results/calib_visa
  1. AUROC đơn biến (test/good vs train/good) cho từng thống kê, từng category; Mann–Whitney + BH.
  2. AUROC đa biến (logistic, CV 5-fold lặp 5 lần) và null hoán vị (50 lần): ảnh có tách được không.
  3. Spearman giữa mức tách được và độ thổi FPR (Δ@0.10) / shift AUROC của detector.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATS = ["L_mean", "L_std", "L_p01", "L_p99", "R", "G", "B", "sat", "sharp", "noise", "grad", "cx", "cy",
         "border_L", "border_std"]
DETS = ["P1_wrn_max", "P2_dino_top1", "A_clscat_neg"]


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def cv_auc(X, y, seed=0, perm=False):
    rng = np.random.default_rng(seed)
    if perm:
        y = rng.permutation(y)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5 if not perm else 1, random_state=seed)
    out = []
    for tr, te in cv.split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
        m.fit(X[tr], y[tr]); out.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(out))


def md(df, f="{:.3f}"):
    return df.to_markdown() if f == "{}" else df.to_markdown(floatfmt=f[2:-1])


def main(csv, out, cals):
    os.makedirs(out, exist_ok=True)
    S = pd.concat([pd.read_csv(c) for c in csv.split(",")], ignore_index=True)
    S = S[S.ds.isin(cals)]
    # chỉ giữ ảnh normal: ảnh lỗi trong test nhận biết theo đường dẫn
    S = S[~((S.split == "test") & ~S.img.str.contains("/good/|/Normal/", regex=True))]
    L = ["# Thống kê ảnh: train/good vs test/good\n",
         f"Số ảnh: {len(S)} ({S.groupby(['ds', 'split']).size().to_dict()})\n"]

    # Kích thước ảnh và chế độ màu
    L.append("## 0. Kích thước và chế độ màu (số ảnh theo cặp giá trị)\n")
    sz = S.assign(size=S.W.astype(str) + "x" + S.H.astype(str) + " " + S["mode"]) \
        .groupby(["ds", "cat", "split"])["size"].agg(lambda v: ", ".join(sorted(set(v))))
    diff = sz.unstack("split")
    diff = diff[diff["train"] != diff["test"]]
    L.append("Category có phân bố kích thước/chế độ màu khác nhau giữa train và test:\n")
    L.append(md(diff) if len(diff) else "_không có_")

    # 1. Đơn biến
    rows = []
    for (ds, cat), g in S.groupby(["ds", "cat"]):
        y = (g.split == "test").to_numpy().astype(int)
        for f in FEATS:
            x = g[f].to_numpy()
            a = roc_auc_score(y, x)
            p = stats.mannwhitneyu(x[y == 1], x[y == 0]).pvalue
            d = (np.median(x[y == 1]) - np.median(x[y == 0])) / (stats.iqr(x[y == 0]) + 1e-9)
            rows.append(dict(ds=ds, cat=cat, feat=f, auroc=a, p=p, med_shift_iqr=d))
    U = pd.DataFrame(rows)
    U = U.dropna(subset=["p"])  # thống kê hằng (vd. độ bão hòa của ảnh xám)
    U["q"] = U.groupby("ds").p.transform(bh)
    U["sep"] = (U.auroc - 0.5).abs() + 0.5
    U.to_csv(os.path.join(out, "univariate.csv"), index=False)
    L.append("\n## 1. Đơn biến: AUROC(test/good vs train/good); 0.5 = không khác\n")
    L.append("Tỉ lệ cặp (category, thống kê) có q < 0.05 (BH trong mỗi bộ dữ liệu):\n")
    L.append(md(U.groupby("ds").apply(lambda g: pd.Series(dict(frac_q05=(g.q < 0.05).mean(),
                                                                 med_sep=g.sep.median(), max_sep=g.sep.max())))))
    L.append("\nThống kê tách rõ nhất theo category (max |AUROC − 0.5|):\n")
    U["rk"] = U.groupby(["ds", "cat"]).sep.rank(ascending=False, method="first")
    top = U[U.rk <= 3].sort_values(["ds", "cat", "rk"])
    top = top.assign(s=top.feat + " " + top.auroc.map("{:.2f}".format) + " (" + top.med_shift_iqr.map("{:+.1f}".format) + ")")
    L.append("Dạng: thống kê AUROC (dịch trung vị test so với train, theo IQR của train).\n")
    L.append(md(top.pivot_table(index=["ds", "cat"], columns="rk", values="s", aggfunc="first")
                .rename(columns={1.0: "top1", 2.0: "top2", 3.0: "top3"}), "{}"))
    L.append("\nTrung vị |AUROC − 0.5| + 0.5 theo thống kê:\n")
    L.append(md(U.pivot_table(index="feat", columns="ds", values="sep", aggfunc="median")))

    # 2. Đa biến
    rows = []
    for (ds, cat), g in S.groupby(["ds", "cat"]):
        X = g[FEATS].to_numpy(np.float64); y = (g.split == "test").to_numpy().astype(int)
        a = cv_auc(X, y)
        null = [cv_auc(X, y, seed=s, perm=True) for s in range(50)]
        rows.append(dict(ds=ds, cat=cat, n_train=int((y == 0).sum()), n_test=int(y.sum()), cv_auroc=a,
                         null_mean=np.mean(null), null_q95=np.quantile(null, 0.95),
                         p_perm=(1 + sum(n >= a for n in null)) / 51))
    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(out, "multivariate.csv"), index=False)
    L.append("\n## 2. Đa biến: logistic trên 15 thống kê, CV 5×5; null = 50 hoán vị nhãn (p_perm nhỏ nhất có thể = 1/51 ≈ 0.02)\n")
    L.append(md(M.set_index(["ds", "cat"])))
    L.append("\nTóm tắt: số category tách được (p_perm < 0.05) và trung vị CV AUROC:\n")
    L.append(md(M.groupby("ds").apply(lambda g: pd.Series(dict(n_sig=int((g.p_perm < 0.05).sum()), n=len(g),
                                                                 med_cv=g.cv_auroc.median())))))

    # 3. Liên hệ với detector
    L.append("\n## 3. Liên hệ với độ thổi FPR và shift AUROC của detector (Spearman qua category)\n")
    for ds, cal in cals.items():
        R = pd.read_csv(os.path.join(cal, "e1_e2_per_split.csv"))
        R = R[R.det.isin(DETS)]
        C = R.groupby(["det", "cat"]).agg(dfpr=("fpr_test@0.1", "mean"), h=("fpr_hold@0.1", "mean"),
                                          shift=("shift_auroc", "mean")).reset_index()
        C["dfpr"] -= C.h
        m = M[M.ds == ds].set_index("cat")
        for det in DETS:
            c = C[C.det == det].set_index("cat").join(m, how="inner")
            r1 = stats.spearmanr(c.cv_auroc, c.dfpr); r2 = stats.spearmanr(c.cv_auroc, c["shift"])
            L.append(f"- {ds} {det}: ρ(CV AUROC ảnh, ΔFPR) = {r1.statistic:.2f} (p = {r1.pvalue:.3f}); "
                     f"ρ(CV AUROC ảnh, shift AUROC) = {r2.statistic:.2f} (p = {r2.pvalue:.3f})")
    open(os.path.join(out, "report_imgstats.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]))
