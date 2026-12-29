#!/usr/bin/env python3
"""Phân tích theo paper/prereg_factors.md.  python3 analyze_factors.py out_dir factors.csv.gz ..."""
import sys
import numpy as np, pandas as pd
from scipy import stats
from analyze_interv import flag, auc, w

ARMS = ["G", "L", "R", "all"]
out, T = sys.argv[1], pd.concat([pd.read_csv(f, dtype={"cat": str}) for f in sys.argv[2:]])
rows = []
for (ds, cat, s), g in T.groupby(["ds", "cat", "split"]):
    X = {k: v for k, v in g.groupby(["arm", "role", "label"])}
    for d in ("P1", "P2"):
        v = lambda arm, role, l=0, c=d: X[arm, role, l][c].values
        for a in (.10, .05):
            r = dict(ds=ds, cat=cat, det=d, alpha=a, hold_Gplac=flag(v("raw", "calib"), v("Gplac", "hold"), a).mean(),
                     sh_max=auc(v("raw", "test"), v("raw", "calib")), sh_med=auc(v("raw", "test", 0, d + "med"), v("raw", "calib", 0, d + "med")))
            for arm in ["raw"] + ARMS:
                b = "raw" if arm == "G" else arm; cal = v(b, "calib")
                r[f"hold_{arm}"] = flag(cal, v(b, "hold"), a).mean(); r[f"test_{arm}"] = flag(cal, v(arm, "test"), a).mean()
                r[f"tpr_{arm}"] = flag(cal, v(arm, "test", 1), a).mean(); r[f"auroc_{arm}"] = auc(v(arm, "test", 1), v(arm, "test"))
            rows.append(r)
C = pd.DataFrame(rows).groupby(["ds", "det", "alpha", "cat"]).mean(); C.to_csv(out + "/per_cat.csv")
R = []
for (ds, d, a), g in C.groupby(level=[0, 1, 2]):
    ex = g.test_raw - g.hold_raw; ps = {}
    for arm in ARMS:
        ps[arm] = w(ex - (g[f"test_{arm}"] - g[f"hold_{arm}"]))
    o = sorted(ps, key=ps.get); holm, m = {}, 0
    for i, k in enumerate(o):
        m = max(m, min(1, ps[k] * (4 - i))); holm[k] = m
    for arm in ["raw"] + ARMS:
        e = g[f"test_{arm}"] - g[f"hold_{arm}"]
        R.append(dict(ds=ds, det=d, alpha=a, arm=arm, n=len(g), hold=g[f"hold_{arm}"].mean(), test=g[f"test_{arm}"].mean(), excess=e.mean(),
                      removed=1 - e.mean() / ex.mean() if ex.mean() > .02 else np.nan, p=ps.get(arm), p_holm=holm.get(arm), p_still=w(e),
                      tpr=g[f"tpr_{arm}"].mean(), auroc=g[f"auroc_{arm}"].mean(), hold_Gplac=g.hold_Gplac.mean()))
R = pd.DataFrame(R); R.to_csv(out + "/summary.csv", index=False); print(R.round(3).to_string(index=False))
for (ds, d), g in C.xs(.1, level="alpha").groupby(level=[0, 1]):
    g = g.droplevel([0, 1])
    t = pd.DataFrame({"ex_" + k: g[f"test_{k}"] - g[f"hold_{k}"] for k in ["raw"] + ARMS} | {"sh_max": g.sh_max, "sh_med": g.sh_med} | {"tpr_" + k: g[f"tpr_{k}"] for k in ("raw", "L", "R", "all")})
    print(f"\n{ds} {d}\n{t.round(2).to_string()}")
