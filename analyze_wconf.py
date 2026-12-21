#!/usr/bin/env python3
"""Tổng hợp pilot wconf và đối chiếu tiêu chí đăng ký trước (paper/prereg_wconf.md).
Dùng: python3 analyze_wconf.py <wconf_mvtec.csv> <wconf_visa.csv> <out_md>
"""
import sys

import numpy as np
import pandas as pd

METHODS = ["train", "tail", "wscore", "wimg", "oracle"]


def agg(R):
    """Trung bình theo category của trung bình qua (split, rep)."""
    c = R.groupby(["ds", "det", "method", "mode", "alpha", "cat"])[["fpr", "tpr", "ess", "pi_U"]].mean().reset_index()
    return c.groupby(["ds", "det", "method", "mode", "alpha"])[["fpr", "tpr", "ess", "pi_U"]].mean().reset_index(), c


def main(mv, vi, out):
    R = pd.concat([pd.read_csv(mv), pd.read_csv(vi)])
    A, C = agg(R)
    L = ["# Pilot: hiệu chỉnh ngưỡng không nhãn (đối chiếu đăng ký trước)\n"]
    for a in [0.10, 0.05]:
        L.append(f"\n## α = {a}: FPR / TPR theo phương pháp (trung bình theo category)\n")
        for mode in ["natural", "low", "high"]:
            t = A[(A.alpha == a) & (A["mode"] == mode)]
            piv = t.assign(v=t.fpr.map("{:.3f}".format) + " / " + t.tpr.map("{:.3f}".format)) \
                .pivot_table(index=["ds", "det"], columns="method", values="v", aggfunc="first")[METHODS]
            pi = t.groupby("ds").pi_U.mean().round(2).to_dict()
            L.append(f"\n**U: {mode}** (π_U thực tế: {pi})\n")
            L.append(piv.to_markdown())
    e = A[(A.method == "wimg") & (A.alpha == 0.10) & (A["mode"] == "natural")]
    L.append("\nESS trung bình của trọng số calib (wimg, natural): " +
             ", ".join(f"{r.ds} {r.det}: {r.ess:.1f}" for r in e.itertuples()))

    # Tiêu chí
    def g(ds, det, meth, mode="natural", col="fpr", a=0.10):
        return float(A[(A.ds == ds) & (A.det == det) & (A.method == meth) & (A["mode"] == mode) & (A.alpha == a)][col].iloc[0])

    L.append("\n## Đối chiếu tiêu chí (P1, P2; α = 0.10)\n")
    allok = {}
    for det in ["P1_wrn_max", "P2_dino_top1"]:
        c1 = 0.08 <= g("mvtec", det, "wimg") <= 0.12
        c2 = g("mvtec", det, "wimg", col="tpr") >= g("mvtec", det, "train", col="tpr") - 0.05
        c3 = abs(g("visa", det, "wimg") - g("visa", det, "train")) <= 0.02 and \
            g("visa", det, "wimg", col="tpr") >= g("visa", det, "train", col="tpr") - 0.05
        dw = abs(g("mvtec", det, "wimg", "high") - g("mvtec", det, "wimg", "low"))
        dt = abs(g("mvtec", det, "tail", "high") - g("mvtec", det, "tail", "low"))
        c4 = dw <= 0.03 and dw < dt
        c5 = abs(g("mvtec", det, "wimg", "high") - 0.10) < abs(g("mvtec", det, "wscore", "high") - 0.10)
        allok[det] = (c1, c2, c3, c4, c5)
        L.append(f"- **{det}**")
        L.append(f"  1. MVTec FPR(wimg) = {g('mvtec', det, 'wimg'):.3f} ∈ [0.08, 0.12]: {'ĐẠT' if c1 else 'TRƯỢT'} "
                 f"(train {g('mvtec', det, 'train'):.3f})")
        L.append(f"  2. MVTec TPR(wimg) = {g('mvtec', det, 'wimg', col='tpr'):.3f} ≥ TPR(train) − 0.05 = "
                 f"{g('mvtec', det, 'train', col='tpr') - 0.05:.3f}: {'ĐẠT' if c2 else 'TRƯỢT'}")
        L.append(f"  3. VisA FPR {g('visa', det, 'wimg'):.3f} vs {g('visa', det, 'train'):.3f}, TPR "
                 f"{g('visa', det, 'wimg', col='tpr'):.3f} vs {g('visa', det, 'train', col='tpr'):.3f}: {'ĐẠT' if c3 else 'TRƯỢT'}")
        L.append(f"  4. |ΔFPR| cao−thấp: wimg {dw:.3f}, tail {dt:.3f}: {'ĐẠT' if c4 else 'TRƯỢT'}")
        L.append(f"  5. π cao: |FPR−0.10| wimg {abs(g('mvtec', det, 'wimg', 'high') - .1):.3f} vs wscore "
                 f"{abs(g('mvtec', det, 'wscore', 'high') - .1):.3f}: {'ĐẠT' if c5 else 'TRƯỢT'}")
    L.append("\n## Theo category (MVTec, P1, α = 0.10, natural): FPR train → wimg (oracle)\n")
    cc = C[(C.ds == "mvtec") & (C.det == "P1_wrn_max") & (C.alpha == 0.10) & (C["mode"] == "natural")]
    piv = cc.pivot_table(index="cat", columns="method", values=["fpr", "tpr", "ess"])
    L.append(piv[[("fpr", "train"), ("fpr", "wimg"), ("fpr", "oracle"), ("tpr", "train"), ("tpr", "wimg"),
                  ("ess", "wimg")]].round(3).to_markdown())
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:4])
