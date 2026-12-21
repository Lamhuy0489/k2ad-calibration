#!/usr/bin/env python3
"""Mô phỏng ngưỡng rank few-shot kiểu Thai & Nguyen (2026) trên điểm số sẵn có, ảnh SẠCH.

Với mỗi (detector, category, split, lần lặp): rút k ảnh support từ calib (train/good), alarm khi
p = (1 + #{support >= s}) / (k + 1) <= α. Đo FAR trên hold (đối chứng cùng phân phối) và test/good.
Dưới exchangeability, FAR kỳ vọng = floor((k+1)α)/(k+1): 0.200 (k=4) và 0.111 (k=8) ở α = 0.20.

Khác Thai & Nguyen: điểm số của ta tính với bank/mô hình dựng từ split fit (nhiều ảnh), không fit lại
trên k ảnh; vậy đây chỉ mô phỏng bước *ngưỡng*, không mô phỏng scorer few-shot.
Dùng: python3 sim_loio.py <stage1_dir> <out_csv> [n_rep]
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

DETS = ["P1_wrn_max", "P2_dino_top1", "A_clscat_neg"]
KS, ALPHA = [4, 8], 0.20


def main(d, out, n_rep=200):
    S = pd.read_csv(f"{d}/scores.csv", usecols=["cat", "split", "role", "label"] + DETS)
    rng = np.random.default_rng(0)
    rows = []
    for (cat, sp), g in S.groupby(["cat", "split"]):
        cal, hold = g[g.role == "calib"], g[g.role == "hold"]
        tg = g[(g.role == "test") & (g.label == 0)]
        for det in DETS:
            c, h, t = cal[det].to_numpy(), hold[det].to_numpy(), tg[det].to_numpy()
            for k in KS:
                fh, ft = [], []
                for _ in range(n_rep):
                    sup = rng.choice(c, k, replace=False)
                    for x, acc in [(h, fh), (t, ft)]:
                        p = (1 + (sup[None, :] >= x[:, None]).sum(1)) / (k + 1)
                        acc.append((p <= ALPHA + 1e-9).mean())
                rows.append(dict(det=det, cat=cat, split=sp, k=k, far_hold=np.mean(fh), far_test=np.mean(ft)))
    R = pd.DataFrame(rows)
    R.to_csv(out, index=False)
    C = R.groupby(["det", "k", "cat"])[["far_hold", "far_test"]].mean().reset_index()
    print(f"\n{d}: α = {ALPHA}, FAR kỳ vọng 0.200 (k=4), 0.111 (k=8); trung bình theo category")
    for (det, k), g in C.groupby(["det", "k"]):
        w = stats.wilcoxon(g.far_test, g.far_hold, alternative="greater")
        print(f"  {det:13s} k={k}: hold {g.far_hold.mean():.3f}  test/good {g.far_test.mean():.3f}  "
              f"(#cat test>hold {(g.far_test > g.far_hold).sum()}/{len(g)}, p={w.pvalue:.3g})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200)
