#!/usr/bin/env python3
"""Phân tích theo paper/prereg_blocks.md.  python3 analyze_blocks.py results/blocks"""
import glob, sys
import pandas as pd
from scipy import stats

d = sys.argv[1]
B = pd.concat([pd.read_csv(f, dtype={"cat": str}) for f in sorted(glob.glob(d + "/*/blocks.csv"))])
M = B.groupby(["ds", "det", "alpha", "kind", "scheme", "cat"])[["fpr_hold", "fpr_test", "tpr"]].mean()
w = lambda x, alt="greater": stats.wilcoxon(x, alternative=alt).pvalue if (x != 0).any() else 1.0
rows, inc = [], {}
for (ds, det, a), g in M.groupby(level=[0, 1, 2]):
    v = lambda kind, sch, c: g.loc[(ds, det, a, kind, sch), c]
    i = v("split", "block", "fpr_hold") - v("split", "rand", "fpr_hold"); ex = v("split", "rand", "fpr_test") - v("split", "rand", "fpr_hold")
    inc[ds, det, a] = i; rho = stats.spearmanr(i, ex)
    r = dict(ds=ds, det=det, alpha=a, n=len(i), hold_rand=v("split", "rand", "fpr_hold").mean(), hold_block=v("split", "block", "fpr_hold").mean(),
             hold_clust=v("split", "clust", "fpr_hold").mean(), test_rand=v("split", "rand", "fpr_test").mean(), p1_block=w(i), rho=rho[0], p2_rho=rho[1])
    base = v("cv", "rand", "fpr_test").mean()
    for s in ("rand", "block", "clust"):
        f = v("cv", s, "fpr_test")
        r[f"cv_{s}"], r[f"cvtpr_{s}"] = f.mean(), v("cv", s, "tpr").mean()
        if s != "rand":
            r[f"removed_{s}"] = (base - f.mean()) / (base - a) if base > a + .02 else float("nan")
            r[f"p_{s}"] = w(v("cv", "rand", "fpr_test") - f)
    rows.append(r)
R = pd.DataFrame(rows).set_index(["ds", "det", "alpha"]); R.to_csv(d + "/summary.csv")
print(R.T.round(3).to_string())
if ("mvtec", "P2", .1) in inc and ("visa", "P2", .1) in inc:
    print("block inflation MVTec > VisA (P2):", stats.mannwhitneyu(inc["mvtec", "P2", .1], inc["visa", "P2", .1], alternative="greater").pvalue)
S = M.xs(.1, level="alpha").reset_index()
for ds, det in S[["ds", "det"]].drop_duplicates().values:
    g = S[(S.ds == ds) & (S.det == det)].pivot(index="cat", columns=["kind", "scheme"], values=["fpr_hold", "fpr_test", "tpr"])
    t = pd.DataFrame({"hold_rand": g["fpr_hold", "split", "rand"], "hold_block": g["fpr_hold", "split", "block"], "test_rand": g["fpr_test", "split", "rand"],
                      **{f"cv_{s}": g["fpr_test", "cv", s] for s in ("rand", "block", "clust")}, **{f"tpr_{s}": g["tpr", "cv", s] for s in ("rand", "block", "clust")}})
    print(f"\n{ds} {det}\n{t.round(2).to_string()}")
