#!/usr/bin/env python3
"""Hình cho bài (tĩnh, nền sáng). Dùng: python3 make_figs.py results/calib results/stage2_pilot results/stage2_full [results/calib_visa]"""
import os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

C = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
NAMES = {"P1_wrn_max": "PatchCore-WRN50", "P2_dino_top1": "PatchCore-DINOv2", "A_clscat_neg": "A: raw DINOv2 |CLS|",
         "B_proj_neg": "B: PolarReg −ρ"}
ORDER = ["P1_wrn_max", "P2_dino_top1", "A_clscat_neg", "B_proj_neg"]


def fig1(cal, out):
    R = pd.read_csv(os.path.join(cal, "e1_e2_per_split.csv"))
    c = R.groupby(["det", "cat"])[["fpr_hold@0.1", "fpr_test@0.1"]].mean().reset_index()
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8), sharex=True, sharey=True)
    for ax, det in zip(axs, ORDER):
        g = c[c.det == det]
        ax.plot([0, 0.75], [0, 0.75], color=INK2, lw=1, ls="--")
        ax.axhline(0.1, color=INK2, lw=0.8, ls=":")
        ax.scatter(g["fpr_hold@0.1"], g["fpr_test@0.1"], s=28, color=C[0], edgecolor="white", linewidth=1.2, zorder=3)
        for _, r in g.nlargest(2, "fpr_test@0.1").iterrows():
            ax.annotate(r["cat"], (r["fpr_hold@0.1"], r["fpr_test@0.1"]), xytext=(4, -3), textcoords="offset points",
                        fontsize=7.5, color=INK)
        ax.set_title(NAMES[det], fontsize=9, color=INK)
        ax.set_xlim(0, 0.2); ax.set_ylim(0, 0.75); ax.set_xticks([0, 0.1, 0.2])
        ax.set_xlabel("FPR on held-out train/good")
    axs[0].set_ylabel("FPR on official test/good")
    fig.suptitle("Conformal threshold at α = 0.10 (dotted): valid on held-out normals, inflated on test/good",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_fpr_hold_vs_test.png"), dpi=200); plt.close(fig)


def fig4(mv, others, out):
    """MVTec vs VisA, cùng trục: FPR test/good theo category ở α = 0.10."""
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.8), sharex=True, sharey=True)
    for ax, det in zip(axs, ORDER[:3]):
        ax.plot([0, 0.75], [0, 0.75], color=INK2, lw=1, ls="--")
        ax.axhline(0.1, color=INK2, lw=0.8, ls=":")
        for d, col, lab in [(mv, C[0], "MVTec AD (15)")] + [(o, C[1 + i], n) for i, (o, n) in enumerate(others)]:
            R = pd.read_csv(os.path.join(d, "e1_e2_per_split.csv"))
            g = R[R.det == det].groupby("cat")[["fpr_hold@0.1", "fpr_test@0.1"]].mean()
            ax.scatter(g["fpr_hold@0.1"], g["fpr_test@0.1"], s=28, color=col, edgecolor="white", linewidth=1.2,
                       zorder=3, label=lab)
        ax.set_title(NAMES[det], fontsize=9, color=INK)
        ax.set_xlim(0, 0.2); ax.set_ylim(0, 0.75); ax.set_xticks([0, 0.1, 0.2])
        ax.set_xlabel("FPR on held-out train/good")
    axs[0].set_ylabel("FPR on official test/good")
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Same pipeline, same splits: FPR on held-out vs official test normals (α = 0.10)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_mvtec_vs_visa.png"), dpi=200); plt.close(fig)


def fig2(s2p, s2f, out):
    B = pd.concat([pd.read_csv(os.path.join(d, "scores2.csv")) for d in [s2p, s2f]])
    B = B[B.step == 300]
    D = pd.concat([pd.read_csv(os.path.join(d, "diag2.csv")) for d in [s2p, s2f]])
    fitm = D[D.step == 300].rho_fit_mean.mean()
    groups = [("held-out train/good", B[B.role.isin(["calib", "hold"])].rho),
              ("test/good", B[(B.role == "test") & (B.label == 0)].rho),
              ("test/defect", B[(B.role == "test") & (B.label == 1)].rho)]
    fig, ax = plt.subplots(figsize=(6, 3))
    bins = np.linspace(0, 22, 56)
    for (n, v), col in zip(groups, C):
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=col, label=f"{n} (n={len(v)})")
    x = np.linspace(0, 22, 400)
    ax.plot(x, stats.chi(256).pdf(x), color=INK2, lw=1.5, ls="--", label="χ₂₅₆ target (PolarReg)")
    ax.axvline(stats.chi(256).ppf(0.05), color=INK2, lw=0.8, ls=":")
    ax.text(stats.chi(256).ppf(0.05) - 0.2, ax.get_ylim()[1] * 0.92, "χ₂₅₆ 5% quantile", ha="right", fontsize=7.5,
            color=INK2)
    ax.annotate(f"mean ρ on fit\n(training) images\n= {fitm:.1f} ≈ √256", (fitm, 0), xytext=(17.0, 0.30),
                textcoords="data", fontsize=7.5, color=INK, ha="left",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("ρ = ‖projector output‖ (eval mode, pooled over 15 categories × 3 splits)")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_rho_vs_chi.png"), dpi=200); plt.close(fig)


def fig3(cal, out):
    E = pd.read_csv(os.path.join(cal, "e4_recal.csv"))
    E = E[(E.alpha == 0.1) & E.attainable]
    g = E.groupby(["det", "variant"]).fpr.mean().unstack()
    var = [("train_calib", "calib = train/good split"), ("train+R", "calib = train/good ∪ R"),
           ("target_R", "calib = R (target normals)")]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    w = 0.26; x = np.arange(len(ORDER))
    for i, ((v, lab), col) in enumerate(zip(var, C)):
        vals = g.loc[ORDER, v].values
        ax.bar(x + (i - 1) * w, vals, w - 0.03, color=col, label=lab)
    ax.axhline(0.1, color=INK, lw=1, ls="--"); ax.text(len(ORDER) - 0.45, 0.103, "α = 0.10", fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([NAMES[d] for d in ORDER], fontsize=8)
    ax.set_ylabel("FPR on E (half of test/good)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1, 1.25), ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_recalibration.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    cal, s2p, s2f = sys.argv[1:4]
    fig1(cal, cal); fig2(s2p, s2f, cal); fig3(cal, cal)
    if len(sys.argv) > 4:  # thêm các thư mục calib khác: results/calib_visa results/calib_mpdd
        names = {"calib_visa": "VisA (12)", "calib_mpdd": "MPDD (6)"}
        fig4(cal, [(d, names.get(os.path.basename(d.rstrip("/")), d)) for d in sys.argv[4:]], cal)
