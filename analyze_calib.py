#!/usr/bin/env python3
"""Phân tích hướng calibration (chỉ CPU, dùng lại điểm số giai đoạn 1 + 2).

E1  FPR trên hold vs test/good chính thức với ngưỡng conformal (calib 20% train/good), mọi detector.
E2  Chẩn đoán vi phạm exchangeability: AUROC phân biệt test/good với calib bằng chính điểm số,
    và tương quan của nó với độ thổi phồng FPR.
E3  Phương sai hữu hạn mẫu: FPR hold qua 10 lần chia so với phân phối Beta lý thuyết của conformal.
E4  Hiệu chỉnh lại bằng ảnh normal của miền đích: chia test/good thành R (calib) và E (đánh giá),
    R ∩ E = ∅, lặp lại nhiều lần.
E5  Null lý thuyết chi_d (PolarReg) vs conformal cho B.

Dùng: python3 analyze_calib.py results/stage1_v1 results/stage2_pilot results/stage2_full out_dir
"""
import os, sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ALPHAS = [0.05, 0.10]
TEX = {"carpet", "grid", "leather", "tile", "wood"}
DET = {"P1_wrn_max": "PatchCore-WRN", "P2_dino_top1": "PatchCore-DINO", "A_clscat_neg": "A: |CLS| DINOv2",
       "B_proj_neg": "B: -rho PolarReg"}


def long_table(s1, s2p, s2f):
    A = pd.read_csv(os.path.join(s1, "scores.csv"))
    keep = ["cat", "split", "role", "img", "defect", "label"]
    rows = [A[keep].assign(det=c, score=A[c]) for c in ["P1_wrn_max", "P2_dino_top1", "A_clscat_neg"]]
    if s2p == "-":
        T = pd.concat(rows, ignore_index=True)
        T["grp"] = np.where(T.role != "test", T.role, np.where(T.label == 0, "test_good", "test_defect"))
        return T, None
    Bs = []
    for d in [s2p, s2f]:
        B = pd.read_csv(os.path.join(d, "scores2.csv"))
        Bs.append(B[B.step == 300])
    B = pd.concat(Bs)
    rows.append(B[keep].assign(det="B_proj_neg", score=-B.rho))
    T = pd.concat(rows, ignore_index=True)
    T["grp"] = np.where(T.role != "test", T.role, np.where(T.label == 0, "test_good", "test_defect"))
    return T, B


def conf_reject(cal, s, a):
    cal = np.sort(cal)
    p = (1 + len(cal) - np.searchsorted(cal, s, side="left")) / (len(cal) + 1)
    return p <= a


def e1_e2(T):
    rec = []
    for (det, cat, k), g in T.groupby(["det", "cat", "split"]):
        cal = g[g.grp == "calib"].score.values
        hold = g[g.grp == "hold"].score.values
        tg = g[g.grp == "test_good"].score.values
        td = g[g.grp == "test_defect"].score.values
        r = dict(det=det, cat=cat, split=k, n_cal=len(cal), n_tg=len(tg),
                 shift_auroc=roc_auc_score(np.r_[np.zeros(len(cal)), np.ones(len(tg))], np.r_[cal, tg]),
                 hold_auroc=roc_auc_score(np.r_[np.zeros(len(cal)), np.ones(len(hold))], np.r_[cal, hold]))
        for a in ALPHAS:
            r[f"fpr_hold@{a}"] = conf_reject(cal, hold, a).mean()
            r[f"fpr_test@{a}"] = conf_reject(cal, tg, a).mean()
            r[f"tpr@{a}"] = conf_reject(cal, td, a).mean()
        rec.append(r)
    return pd.DataFrame(rec)


def e3(R):
    """FPR hold của conformal, cố định calib, là Beta(n+1-l, l), l = floor((n+1)a) (Vovk 2012; Angelopoulos & Bates)."""
    out = []
    for (det, cat), g in R.groupby(["det", "cat"]):
        n = int(g.n_cal.iloc[0])
        for a in ALPHAS:
            l = int(np.floor((n + 1) * a))
            if l < 1:
                out.append(dict(det=det, cat=cat, alpha=a, n_cal=n, attainable=False)); continue
            # quantile của phân phối coverage miss: FPR ~ Beta(l, n+1-l)
            lo, hi = stats.beta(l, n + 1 - l).ppf([0.05, 0.95])
            out.append(dict(det=det, cat=cat, alpha=a, n_cal=n, attainable=True,
                            theo_mean=l / (n + 1), theo_q05=lo, theo_q95=hi,
                            emp_mean_hold=g[f"fpr_hold@{a}"].mean(), emp_sd_hold=g[f"fpr_hold@{a}"].std(),
                            emp_mean_test=g[f"fpr_test@{a}"].mean()))
    return pd.DataFrame(out)


def e4(T, reps=200, seed=0):
    """Hiệu chỉnh lại bằng một nửa test/good (R), đánh giá trên nửa còn lại (E) + mọi ảnh lỗi.
    Ba biến thể: cal = calib train (gốc), cal = R, cal = calib ∪ R. Chỉ lần chia 0 của mỗi detector
    để calib train cố định; biến động đến từ cách chia R/E."""
    rng = np.random.RandomState(seed)
    out = []
    for (det, cat), g in T[T.split == T.groupby("det").split.transform("min")].groupby(["det", "cat"]):
        cal = g[g.grp == "calib"].score.values
        tg = g[g.grp == "test_good"].score.values
        td = g[g.grp == "test_defect"].score.values
        m = len(tg) // 2
        for _ in range(reps):
            perm = rng.permutation(len(tg)); Rr, E = tg[perm[:m]], tg[perm[m:]]
            for name, c in [("train_calib", cal), ("target_R", Rr), ("train+R", np.r_[cal, Rr])]:
                for a in ALPHAS:
                    att = np.floor((len(c) + 1) * a) >= 1
                    out.append(dict(det=det, cat=cat, variant=name, alpha=a, n_cal=len(c), attainable=att,
                                    fpr=conf_reject(c, E, a).mean() if att else np.nan,
                                    tpr=conf_reject(c, td, a).mean() if att else np.nan))
    return pd.DataFrame(out)


def e5(B):
    out = []
    for (cat, k), g in B.groupby(["cat", "split"]):
        cal = -g[g.role == "calib"].rho.values
        hold = -g[g.role == "hold"].rho.values
        t = g[g.role == "test"]
        tg, td = -t[t.label == 0].rho.values, -t[t.label == 1].rho.values
        for a in ALPHAS:
            thr = stats.chi(256).ppf(a)  # đuôi dưới: bất thường nếu rho < thr
            out.append(dict(cat=cat, split=k, alpha=a,
                            chi_fpr_hold=(-hold < thr).mean(), chi_fpr_test=(-tg < thr).mean(),
                            chi_tpr=(-td < thr).mean(),
                            conf_fpr_hold=conf_reject(cal, hold, a).mean(), conf_fpr_test=conf_reject(cal, tg, a).mean(),
                            conf_tpr=conf_reject(cal, td, a).mean(),
                            rho_med_calib=np.median(-cal), rho_med_testgood=np.median(-tg)))
    return pd.DataFrame(out)


def md(df):
    return df.to_markdown(floatfmt=".3f")


def main(s1, s2p, s2f, out):
    os.makedirs(out, exist_ok=True)
    T, B = long_table(s1, s2p, s2f)
    R = e1_e2(T); R.to_csv(os.path.join(out, "e1_e2_per_split.csv"), index=False)
    L = ["# Phân tích hiệu chuẩn (hướng bài viết)\n",
         "Detector: " + ", ".join(f"{k} = {v}" for k, v in DET.items()),
         f"Lần chia: P1/P2/A {T[T.det == 'P1_wrn_max'].split.nunique()} lần chia; "
         f"B {T[T.det == 'B_proj_neg'].split.nunique()} lần chia (bước 300).\n"]

    # E1
    L.append("## E1. FPR conformal: hold (cùng miền với calib) vs test/good chính thức\n")
    agg = R.groupby("det")[[c for c in R.columns if c.startswith(("fpr_", "tpr"))]].mean()
    L.append(md(agg))
    L.append("\nKiểm định theo cặp trên category (trung bình qua lần chia), FPR_test > FPR_hold:\n")
    for det, g in R.groupby("det"):
        c = g.groupby("cat")[["fpr_hold@0.1", "fpr_test@0.1"]].mean()
        dlt = c["fpr_test@0.1"] - c["fpr_hold@0.1"]
        p = stats.wilcoxon(dlt, alternative="greater").pvalue if (dlt != 0).any() else 1.0
        L.append(f"- {DET[det]}: Δ = {dlt.mean():+.3f}, {int((dlt > 0).sum())}/{len(dlt)} category tăng, p = {p:.4f}")
    pc = R.groupby(["cat", "det"])["fpr_test@0.1"].mean().unstack()
    L.append("\nFPR test/good ở α = 0.10 theo category:\n"); L.append(md(pc))

    # E2
    L.append("\n## E2. Vi phạm exchangeability: AUROC(calib vs test/good) bằng chính điểm số\n")
    L.append("0.5 = exchangeable; > 0.5 = test/good có điểm cao hơn calib (bị đẩy về phía bất thường). "
             "Đối chứng: AUROC(calib vs hold) nên ≈ 0.5.\n")
    sh = R.groupby("det")[["hold_auroc", "shift_auroc"]].mean()
    L.append(md(sh))
    L.append("")
    for det, g in R.groupby("det"):
        c = g.groupby("cat")[["shift_auroc", "fpr_test@0.1", "fpr_hold@0.1"]].mean()
        rho, p = stats.spearmanr(c.shift_auroc, c["fpr_test@0.1"] - c["fpr_hold@0.1"])
        L.append(f"- {DET[det]}: Spearman(shift_auroc, FPR_test − FPR_hold) = {rho:.2f} (p = {p:.3f})")
    # mức độ shift có nhất quán giữa các detector? -> shift ở dữ liệu, không ở mô hình
    shc = R.groupby(["cat", "det"]).shift_auroc.mean().unstack()
    L.append("\nShift AUROC theo category:\n"); L.append(md(shc))
    cm = shc.corr(method="spearman")
    L.append("\nTương quan Spearman của shift AUROC giữa các detector (cao = shift do dữ liệu, không do mô hình):\n")
    L.append(md(cm))

    # E3
    E3 = e3(R); E3.to_csv(os.path.join(out, "e3_beta.csv"), index=False)
    L.append("\n## E3. Phương sai hữu hạn mẫu trên hold so với lý thuyết Beta của conformal\n")
    e = E3[E3.attainable]
    if len(e) == 0:
        L.append("- Không có cặp (detector, category, α) nào đạt được α với n_cal này; bỏ qua E3.")
    else:
     inside = ((e.emp_mean_hold >= e.theo_q05) & (e.emp_mean_hold <= e.theo_q95)).mean()
     inside_t = ((e.emp_mean_test >= e.theo_q05) & (e.emp_mean_test <= e.theo_q95)).mean()
     above_t = (e.emp_mean_test > e.theo_q95).mean()
     L.append(f"- Cặp (detector, category, α) đạt được: {len(e)}/{len(E3)} (còn lại n_cal quá nhỏ cho α).")
     L.append(f"- FPR hold trung bình nằm trong khoảng 90% Beta: {inside:.2f}. "
              f"FPR test/good: trong khoảng {inside_t:.2f}, vượt trên q95 {above_t:.2f}.")
     L.append("- Lưu ý: emp_mean là trung bình 10 (B: 3) lần chia nên hẹp hơn khoảng Beta của một lần; "
              "đây là kiểm tra lỏng (bảo thủ theo hướng chấp nhận).\n")
     L.append(md(e.groupby("det")[["theo_mean", "emp_mean_hold", "emp_sd_hold", "emp_mean_test"]].mean()))

    # E4
    E4 = e4(T); E4.to_csv(os.path.join(out, "e4_recal.csv"), index=False)
    L.append("\n## E4. Hiệu chỉnh lại bằng ảnh normal miền đích (một nửa test/good, 200 lần chia R/E)\n")
    L.append("R ∩ E = ∅; FPR đo trên E, TPR trên mọi ảnh lỗi. Chỉ tính khi α đạt được với n_cal.\n")
    g4 = E4.dropna().groupby(["det", "variant", "alpha"])[["fpr", "tpr"]].mean().unstack("alpha")
    L.append(md(g4))
    att = E4.groupby(["variant", "alpha"]).attainable.mean().unstack()
    L.append("\nTỉ lệ (detector, category) đạt được α (target_R thường quá nhỏ cho α = 0.05):\n")
    L.append(md(att))

    # E5
    if B is None:
        open(os.path.join(out, "report_calib.md"), "w").write("\n".join(L) + "\n")
        print("\n".join(L)); return
    E5 = e5(B); E5.to_csv(os.path.join(out, "e5_chi.csv"), index=False)
    L.append("\n## E5. Null lý thuyết chi_256 (PolarReg) vs conformal cho B (3 lần chia, bước 300)\n")
    L.append(md(E5.groupby("alpha")[[c for c in E5.columns if c.startswith(("chi_", "conf_", "rho_"))]].mean()))
    L.append(f"\n√256 = 16; chi_256 q0.05 = {stats.chi(256).ppf(.05):.2f}, q0.10 = {stats.chi(256).ppf(.10):.2f}.")
    open(os.path.join(out, "report_calib.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:5])
