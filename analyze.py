#!/usr/bin/env python3
"""Phân tích offline kết quả giai đoạn 1 (chạy CPU): python3 analyze.py <thư_mục_stage1>
Sinh: report.md, calib_curve.png, auroc_by_group.csv, defect_auroc.csv
"""
import json, os, sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}
MAIN = ["A_cls11_neg", "A_cls11_abs", "A_clscat_neg", "A_patch_maxabsz", "P1_wrn_max", "P2_dino_top1"]


def conformal_p(cal, s):
    cal = np.sort(cal); n = len(cal)
    return (1.0 + n - np.searchsorted(cal, s, side="left")) / (n + 1.0)


def boot_ci(te, col, B=1000, seed=0):
    """CI 95% cho AUROC ảnh của một category: bootstrap phân tầng trên ảnh test (lần chia 0)."""
    rng = np.random.RandomState(seed)
    y, s = te.label.values, te[col].values
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    v = []
    for _ in range(B):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        v.append(roc_auc_score(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


def main(d):
    df = pd.read_csv(os.path.join(d, "scores.csv"))
    cols = [c for c in df.columns if c.startswith(("A_", "P1_", "P2_"))]
    te = df[df.role == "test"]
    # AUROC theo category, trung bình qua các lần chia
    rec = []
    for (cat, k), g in te.groupby(["cat", "split"]):
        for c in cols:
            rec.append(dict(cat=cat, split=k, score=c, auroc=roc_auc_score(g.label, g[c])))
    A = pd.DataFrame(rec).groupby(["cat", "score"]).auroc.mean().unstack()
    A["group"] = ["texture" if c in TEXTURES else "object" for c in A.index]
    grp = A.groupby("group")[cols].mean().T
    grp["all"] = A[cols].mean()
    grp.to_csv(os.path.join(d, "auroc_by_group.csv"))
    # AUROC theo loại lỗi (lần chia 0)
    rec = []
    t0 = te[te.split == 0]
    for cat, g in t0.groupby("cat"):
        for dfc in sorted(set(g.defect) - {"good"}):
            sub = g[g.defect.isin(["good", dfc])]
            for c in cols:
                rec.append(dict(cat=cat, defect=dfc, score=c, auroc=roc_auc_score(sub.label, sub[c])))
    D = pd.DataFrame(rec).pivot_table(index=["cat", "defect"], columns="score", values="auroc")
    D.to_csv(os.path.join(d, "defect_auroc.csv"))
    # Hiệu chuẩn: FPR thực tế theo alpha danh nghĩa
    alphas = np.round(np.arange(0.01, 0.31, 0.01), 2)
    cal_rows = []
    for (cat, k), g in df.groupby(["cat", "split"]):
        cal = g[g.role == "calib"]
        h = g[g.role == "hold"]
        t = g[g.role == "test"]
        for c in cols:
            ph = conformal_p(cal[c].values, h[c].values)
            pt = conformal_p(cal[c].values, t[c].values)
            for al in alphas:
                cal_rows.append(dict(cat=cat, split=k, score=c, alpha=al, n_cal=len(cal),
                                     fpr_hold=np.mean(ph <= al), fpr_test=np.mean(pt[t.label.values == 0] <= al),
                                     tpr=np.mean(pt[t.label.values == 1] <= al)))
    C = pd.DataFrame(cal_rows)
    Cm = C.groupby(["score", "alpha"])[["fpr_hold", "fpr_test", "tpr"]].mean().reset_index()
    Cm.to_csv(os.path.join(d, "calibration_curve.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        for c in MAIN:
            if c not in cols:
                continue
            s = Cm[Cm.score == c]
            ax[0].plot(s.alpha, s.fpr_hold, label=c); ax[1].plot(s.alpha, s.fpr_test, label=c)
        for a, tt in zip(ax, ["FPR trên normal held-out (train)", "FPR trên test/good chính thức"]):
            a.plot([0, .3], [0, .3], "k--", lw=1); a.set_xlabel("α danh nghĩa"); a.set_title(tt)
        ax[0].set_ylabel("FPR thực tế"); ax[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(d, "calib_curve.png"), dpi=150)
    except Exception as e:
        print("bỏ qua hình:", e)
    # Báo cáo
    s = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
    L = ["# Kết quả giai đoạn 1 (đối chứng A + PatchCore)\n",
         f"Số lần chia: {df.split.nunique()}; category: {df.cat.nunique()}\n",
         "## AUROC ảnh trung bình (theo nhóm)\n", grp.round(3).to_markdown(), "\n",
         "## AUROC ảnh theo category, kèm CI 95% bootstrap (lần chia 0)\n"]
    rows = []
    for cat in sorted(A.index):
        r = {"cat": cat}
        for c in MAIN:
            if c in cols:
                lo, hi = boot_ci(t0[t0.cat == cat], c, B=300)
                r[c] = f"{A.loc[cat, c]:.3f} [{lo:.2f},{hi:.2f}]"
        rows.append(r)
    L += [pd.DataFrame(rows).set_index("cat").to_markdown(), "\n",
          "## Hiệu chuẩn conformal (trung bình 15 category × các lần chia)\n"]
    tab = Cm[Cm.alpha.isin([0.01, 0.05, 0.1]) & Cm.score.isin(MAIN)].round(3)
    L += [tab.to_markdown(index=False), "\n"]
    if "n_calib" in s:
        L += ["## Cỡ tập calib và α nhỏ nhất đạt được (1/(n+1))\n",
              pd.DataFrame(s["n_calib"]).T.round(3).to_markdown(), "\n"]
    if os.path.exists(os.path.join(d, "pixel.json")):
        P = json.load(open(os.path.join(d, "pixel.json")))
        pr = [{"cat": c, **{f"{m}_{k}": v for m, dd in P[c].items() for k, v in dd.items()}} for c in P]
        L += ["## Pixel-AUROC / PRO (lần chia 0)\n", pd.DataFrame(pr).set_index("cat").round(3).to_markdown(), "\n"]
    open(os.path.join(d, "report.md"), "w").write("\n".join(L))
    print("\n".join(L[:6]))


if __name__ == "__main__":
    main(sys.argv[1])
