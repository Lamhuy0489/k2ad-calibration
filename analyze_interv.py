#!/usr/bin/env python3
"""Phân tích can thiệp quang trắc theo paper/prereg_interv.md.  python3 analyze_interv.py out_dir interv1.csv [interv2.csv ...]"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

DET = ["P1", "P2", "A"]


def flag(cal, s, a):
    cal = np.sort(cal)
    return (1 + len(cal) - np.searchsorted(cal, s, side="left")) / (len(cal) + 1) <= a


def auc(pos, neg):
    return stats.mannwhitneyu(pos, neg).statistic / len(pos) / len(neg)


def per_cat(T, a):
    out = []
    for (ds, cat, k), g in T.groupby(["ds", "cat", "split"]):
        G = {key: x for key, x in g.groupby(["arm", "role", "label"])}
        for d in DET:
            v = lambda arm, role, l=0: G[arm, role, l][d].values if (arm, role, l) in G else None
            r = dict(ds=ds, cat=cat, split=k, det=d)
            cr, ci = v("raw", "calib"), v("inorm", "calib")
            for arm, cal in [("raw", cr), ("dom", cr), ("aff", cr), ("inorm", ci)]:
                r[f"fpr_{arm}"] = flag(cal, v(arm, "test"), a).mean()
                r[f"tpr_{arm}"] = flag(cal, v(arm, "test", 1), a).mean()
                r[f"shift_{arm}"] = auc(v(arm, "test"), cal)
                r[f"auroc_{arm}"] = auc(v(arm, "test", 1), v(arm, "test"))
            r["hold_raw"] = flag(cr, v("raw", "hold"), a).mean()
            r["hold_rev"] = flag(cr, v("rev", "hold"), a).mean()
            r["hold_plac"] = flag(cr, v("plac", "hold"), a).mean()
            r["hold_inorm"] = flag(ci, v("inorm", "hold"), a).mean()
            if v("raw", "val") is not None:
                r["fpr_val"] = flag(cr, v("raw", "val"), a).mean()
            out.append(r)
    return pd.DataFrame(out).groupby(["ds", "cat", "det"]).mean(numeric_only=True).drop(columns="split").reset_index()


def w(x, alt="greater"):
    x = np.asarray(x, float)
    return stats.wilcoxon(x, alternative=alt).pvalue if np.any(x != 0) else 1.0


def main(out, files):
    os.makedirs(out, exist_ok=True)
    T = pd.concat([pd.read_csv(f, dtype={"cat": str}) for f in files])
    L = ["# Can thiệp quang trắc\n"]
    for a in (0.10, 0.05):
        C = per_cat(T, a); C.to_csv(f"{out}/per_cat_{a}.csv", index=False)
        L.append(f"\n## alpha = {a}\n")
        rows = []
        for (ds, d), g in C.groupby(["ds", "det"]):
            ex = g.fpr_raw - g.hold_raw
            q = dict(ds=ds, det=d, n=len(g), hold=g.hold_raw.mean(), test=g.fpr_raw.mean(), excess=ex.mean(), p_excess=w(ex))
            for arm in ("dom", "aff"):
                q[arm] = g[f"fpr_{arm}"].mean()
                q[f"removed_{arm}"] = (g.fpr_raw - g[f"fpr_{arm}"]).mean() / ex.mean() if ex.mean() > .02 else np.nan
                q[f"p_{arm}"] = w(g.fpr_raw - g[f"fpr_{arm}"])
            q.update(rev=g.hold_rev.mean(), p_rev=w(g.hold_rev - g.hold_raw), plac=g.hold_plac.mean(), p_plac=w(g.hold_plac - g.hold_raw, "two-sided"),
                     rho_rev=stats.spearmanr(g.hold_rev - g.hold_raw, ex)[0],
                     inorm_hold=g.hold_inorm.mean(), inorm=g.fpr_inorm.mean(), p_inorm=w((g.fpr_raw - g.hold_raw) - (g.fpr_inorm - g.hold_inorm)))
            q.update({f"tpr_{x}": g[f"tpr_{x}"].mean() for x in ("raw", "dom", "inorm")})
            q.update({f"auroc_{x}": g[f"auroc_{x}"].mean() for x in ("raw", "dom", "inorm")})
            q.update({f"shift_{x}": g[f"shift_{x}"].mean() for x in ("raw", "dom", "inorm")})
            if "fpr_val" in g: q["val"] = g.fpr_val.mean()
            rows.append(q)
        R = pd.DataFrame(rows); R.to_csv(f"{out}/summary_{a}.csv", index=False)
        L.append(R.set_index(["ds", "det"]).T.to_markdown(floatfmt=".3f"))
    open(f"{out}/report_interv.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
