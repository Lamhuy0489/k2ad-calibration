#!/usr/bin/env python3
"""So sánh B (PolarReg fine-tune) với A (DINOv2 thô) theo cặp, và hiệu chuẩn chi_d lý thuyết vs conformal.
python3 analyze_stage2.py <thư_mục_stage2> <thư_mục_stage1>
"""
import os, sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}
D = 256
ALPHAS = [0.01, 0.05, 0.10]


def conformal_p(cal, s):
    cal = np.sort(cal); n = len(cal)
    return (1.0 + n - np.searchsorted(cal, s, side="left")) / (n + 1.0)


def main(d2, d1):
    B = pd.read_csv(os.path.join(d2, "scores2.csv"))
    A = pd.read_csv(os.path.join(d1, "scores.csv"))
    diag = pd.read_csv(os.path.join(d2, "diag2.csv"))
    splits = sorted(B.split.unique())
    A = A[A.split.isin(splits)]
    B["B_proj_neg"] = -B.rho
    B["B_clscat_neg"] = -B.n_clscat
    L = ["# Giai đoạn 2: B (PolarReg) vs A (DINOv2 thô)\n",
         f"Lần chia: {splits}; category: {B.cat.nunique()}\n", "## Chẩn đoán huấn luyện\n",
         diag.groupby("step")[["align", "polarreg", "rho_fit_mean", "ks_fit", "ks_calib", "eff_rank_calib",
                               "auroc_quick", "sec"]].mean().round(3).to_markdown(), "\n"]
    # AUROC theo cặp
    rec = []
    for (cat, k), g in A[A.role == "test"].groupby(["cat", "split"]):
        for c in ["A_clscat_neg", "A_cls11_neg", "P1_wrn_max", "P2_dino_top1"]:
            rec.append(dict(cat=cat, split=k, step=0, score=c, auroc=roc_auc_score(g.label, g[c])))
    for (cat, k, st), g in B[B.role == "test"].groupby(["cat", "split", "step"]):
        for c in ["B_proj_neg", "B_clscat_neg"]:
            rec.append(dict(cat=cat, split=k, step=st, score=f"{c}@{st}", auroc=roc_auc_score(g.label, g[c])))
    R = pd.DataFrame(rec).groupby(["cat", "score"]).auroc.mean().unstack()
    grp = R.groupby(["texture" if c in TEXTURES else "object" for c in R.index]).mean().T
    grp["all"] = R.mean()
    L += ["## AUROC ảnh (trung bình theo category)\n", grp.round(3).to_markdown(), "\n",
          "## AUROC theo category\n", R.round(3).to_markdown(), "\n"]
    # Wilcoxon B vs A theo category
    L.append("## Kiểm định theo cặp B_proj_neg@step vs A_clscat_neg (Wilcoxon trên category)\n")
    for st in sorted(B.step.unique()):
        c = f"B_proj_neg@{st}"
        diff = R[c] - R["A_clscat_neg"]
        p = stats.wilcoxon(diff).pvalue if len(diff) > 5 else float("nan")
        L.append(f"- bước {st}: Δ trung bình = {diff.mean():+.3f}, thắng {int((diff > 0).sum())}/{len(diff)}, p = {p:.3g}")
    L.append("\n## Hiệu chuẩn: chi_d lý thuyết (bài PolarReg, không cần calib) vs conformal (calib 20%)\n")
    rows = []
    for st in sorted(B.step.unique()):
        Bs = B[B.step == st]
        for al in ALPHAS:
            agg = {m: [] for m in ["chi_fpr_hold", "chi_fpr_test", "chi_tpr", "conf_fpr_hold", "conf_fpr_test", "conf_tpr"]}
            for (cat, k), g in Bs.groupby(["cat", "split"]):
                cal, h, t = g[g.role == "calib"], g[g.role == "hold"], g[g.role == "test"]
                tg, ta = t[t.label == 0], t[t.label == 1]
                pchi = lambda x: stats.chi.cdf(x.rho.values, D)
                agg["chi_fpr_hold"].append(np.mean(pchi(h) <= al))
                agg["chi_fpr_test"].append(np.mean(pchi(tg) <= al))
                agg["chi_tpr"].append(np.mean(pchi(ta) <= al))
                cp = lambda x: conformal_p(-cal.rho.values, -x.rho.values)
                agg["conf_fpr_hold"].append(np.mean(cp(h) <= al))
                agg["conf_fpr_test"].append(np.mean(cp(tg) <= al))
                agg["conf_tpr"].append(np.mean(cp(ta) <= al))
            rows.append(dict(step=st, alpha=al, **{m: float(np.mean(v)) for m, v in agg.items()}))
    L += [pd.DataFrame(rows).round(3).to_markdown(index=False), "\n"]
    open(os.path.join(d2, "report2.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
