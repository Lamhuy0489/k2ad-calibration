#!/usr/bin/env python3
"""Can thiệp quang trắc: lệch màu/độ sáng train-test có GÂY RA phần thổi FPR không? (paper/prereg_interv.md)

Các nhánh (arm). Mọi nhánh trừ inorm dùng bank và calib của ảnh gốc:
  raw   ảnh gốc: calib, hold, test (và val chính thức của LOCO)
  dom   test ánh xạ quantile từng kênh test/good -> train/good (tính cần). Ảnh good: cross-fit 2 nửa.
  aff   như dom nhưng chỉ khớp trung bình + độ lệch chuẩn từng kênh
  rev   hold ánh xạ quantile train/good -> test/good (tính đủ)
  plac  hold ánh xạ quantile S -> train/good, S = mẫu train ngẫu nhiên cỡ bằng test/good (giả dược)
  inorm mọi ảnh (fit, calib, hold, test) tự chuẩn hoá mean/std từng kênh; không cần biết miền đích

PatchCore dùng bank đầy đủ ở mọi bộ dữ liệu. Chia fit/calib/hold trùng với run_stage1.py (cùng seed).
"""
import argparse, glob, os, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

import run_stage1 as S1  # @local

LOCO_CATS = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
BTAD_CATS = ["01", "02", "03"]
EXT = (".png", ".bmp", ".jpg", ".jpeg")


def imgs(d):
    return sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(EXT))


def find(base, cat, ok):
    h = glob.glob(os.path.join(base, "**", cat, "train", ok), recursive=True)
    if not h:
        raise FileNotFoundError(f"{cat}/train/{ok} dưới {base}")
    return os.path.dirname(os.path.dirname(os.path.dirname(min(h, key=len))))


def datasets(base, which):
    """Trả về danh sách (ds, cat, train, test[(path, defect, label)], val)."""
    out = []
    for ds in which:
        if ds in ("loco", "btad"):
            ok, cats = ("good", LOCO_CATS) if ds == "loco" else ("ok", BTAD_CATS)
            root = find(base, cats[0], ok)
            for c in cats:
                te = [(p, "good" if d == ok else d, int(d != ok)) for d in sorted(os.listdir(f"{root}/{c}/test"))
                      for p in imgs(f"{root}/{c}/test/{d}")]
                out.append((ds, c, imgs(f"{root}/{c}/train/{ok}"), te, imgs(f"{root}/{c}/validation/good")))
        else:
            if ds == "visa":
                root, cats, lc = S1.find_root_visa(base), S1.VISA_CATS, S1.list_category_visa
            else:
                cats = S1.CATS if ds == "mvtec" else S1.MPDD_CATS
                root, lc = S1.find_root(base, cats[0]), S1.list_category
            for c in cats:
                tr, te = lc(root, c)
                out.append((ds, c, tr, [(t["path"], t["defect"], t["label"]) for t in te], []))
    return out


# ------------------------------------------------------------------ ảnh và ánh xạ
def load_u8(paths):
    f = lambda p: np.asarray(Image.open(p).convert("RGB").resize((S1.IMG, S1.IMG), Image.BICUBIC))
    if not len(paths):
        return np.zeros((0, S1.IMG, S1.IMG, 3), np.uint8)
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(f, paths)))


def hist(X):
    return np.stack([np.bincount(X[..., c].ravel(), minlength=256) for c in range(3)]).astype(np.float64)


def lut_quantile(Hs, Ht):
    """LUT 3x256: đưa phân phối pixel gộp nguồn về đích, theo CDF điểm giữa."""
    out = np.zeros((3, 256), np.float32)
    v = np.arange(256)
    for c in range(3):
        ps, pt = Hs[c] / Hs[c].sum(), Ht[c] / Ht[c].sum()
        k = pt > 0
        out[c] = np.interp(np.cumsum(ps) - ps / 2, (np.cumsum(pt) - pt / 2)[k], v[k])
    return out


def lut_affine(Hs, Ht):
    v = np.arange(256)
    def ms(H):
        p = H / H.sum(1, keepdims=True); m = p @ v
        return m, np.sqrt((p * (v[None] - m[:, None]) ** 2).sum(1)) + 1e-6
    (ms_, ss), (mt, st) = ms(Hs), ms(Ht)
    return np.clip((v[None] - ms_[:, None]) / ss[:, None] * st[:, None] + mt[:, None], 0, 255).astype(np.float32)


def apply_lut(X, L):
    return np.stack([L[c][X[..., c]] for c in range(3)], -1)


def inorm(X, Ht):
    v = np.arange(256); p = Ht / Ht.sum(1, keepdims=True); m = p @ v
    s = np.sqrt((p * (v[None] - m[:, None]) ** 2).sum(1))
    Y = X.astype(np.float32); mu = Y.mean((1, 2), keepdims=True); sd = Y.std((1, 2), keepdims=True) + 1.0
    return np.clip((Y - mu) / sd * s.astype(np.float32) + m.astype(np.float32), 0, 255)


def feats(X, models, bs, fn=None):
    acc = {}
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        x = (fn(x) if fn else x).astype(np.float32) / 255.0
        x = torch.from_numpy(((x - S1.MEAN) / S1.STD).transpose(0, 3, 1, 2)).float()
        for m in models:
            for k, v in m(x).items():
                if k in ("n_clscat", "f_patch", "f_wrn"):
                    acc.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in acc.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input"); ap.add_argument("--out", default="/kaggle/working/interv")
    ap.add_argument("--ds", default="mvtec"); ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--cats", default="all")
    a = ap.parse_args(argv)
    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    S1.LOG = open(os.path.join(a.out, "log.txt"), "a")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    items = [x for x in datasets(a.data, a.ds.split(",")) if a.cats == "all" or x[1] in a.cats.split(",")]
    for ds, c, tr, te, va in items:  # đếm trước khi tính, để sai dữ liệu thì dừng sớm
        S1.log(f"{ds}/{c}: train={len(tr)} test_good={sum(t[2] == 0 for t in te)} defect={sum(t[2] for t in te)} val={len(va)}")
        assert len(tr) >= 20 and any(t[2] == 0 for t in te) and any(t[2] for t in te), (ds, c)
    models = [S1.Dino(dev, a.mock), S1.WRN(dev, a.mock)]
    S1.log("device", dev, "args", vars(a))
    rows, t0 = [], time.time()
    for ds, cat, tr, te, va in items:
        tc = time.time()
        Xtr, Xte, Xva = load_u8(tr), load_u8([t[0] for t in te]), load_u8(va)
        lab = np.array([t[2] for t in te]); good = np.where(lab == 0)[0]
        rng = np.random.RandomState(12345)
        Htr = hist(Xtr)
        half = rng.permutation(good); h1, h2 = half[:len(half) // 2], half[len(half) // 2:]
        def mapped(kind):
            Y = apply_lut(Xte, kind(hist(Xte[good]), Htr))          # ảnh lỗi: ánh xạ từ mọi test/good
            Y[h1] = apply_lut(Xte[h1], kind(hist(Xte[h2]), Htr))    # good: ánh xạ ước lượng từ nửa kia
            Y[h2] = apply_lut(Xte[h2], kind(hist(Xte[h1]), Htr))
            return Y
        Ls = rng.permutation(len(Xtr))[:min(len(good), len(Xtr) // 2)]
        L_rev, L_pl = lut_quantile(Htr, hist(Xte[good])), lut_quantile(hist(Xtr[Ls]), Htr)
        F_ = {("raw", "tr"): feats(Xtr, models, a.bs), ("raw", "te"): feats(Xte, models, a.bs),
              ("dom", "te"): feats(mapped(lut_quantile), models, a.bs), ("aff", "te"): feats(mapped(lut_affine), models, a.bs),
              ("rev", "tr"): feats(Xtr, models, a.bs, lambda x: apply_lut(x, L_rev)),
              ("plac", "tr"): feats(Xtr, models, a.bs, lambda x: apply_lut(x, L_pl)),
              ("inorm", "tr"): feats(Xtr, models, a.bs, lambda x: inorm(x, Htr)),
              ("inorm", "te"): feats(Xte, models, a.bs, lambda x: inorm(x, Htr))}
        if len(Xva):
            F_[("raw", "va")] = feats(Xva, models, a.bs)
        S1.log(f"{ds}/{cat}: đặc trưng {time.time() - tc:.0f}s")
        meta = {"tr": [(os.path.basename(p), "good", 0) for p in tr],
                "te": [(f"{d}/{os.path.basename(p)}", d, l) for p, d, l in te],
                "va": [(os.path.basename(p), "good", 0) for p in va]}
        for k, sp in enumerate(S1.make_splits(len(tr), a.K, 0)):
            q = [("raw", "calib", "tr", sp["calib"]), ("raw", "hold", "tr", sp["hold"]), ("raw", "test", "te", None),
                 ("dom", "test", "te", None), ("aff", "test", "te", None),
                 ("rev", "hold", "tr", sp["hold"]), ("plac", "hold", "tr", sp["hold"]),
                 ("inorm", "calib", "tr", sp["calib"]), ("inorm", "hold", "tr", sp["hold"]), ("inorm", "test", "te", None)]
            if len(Xva):
                q.append(("raw", "val", "va", None))
            res = [{} for _ in q]
            for bk in ("raw", "inorm"):
                for name, key, side in [("P1", "f_wrn", 28), ("P2", "f_patch", 16)]:
                    bank = S1.build_bank(F_[(bk, "tr")][key][sp["fit"]], dev, 1.0)
                    for r, (arm, role, src, ix) in zip(res, q):
                        if (arm == "inorm") != (bk == "inorm"):
                            continue
                        f = F_[(arm, src)][key]
                        mx, top, _ = S1.patchcore_scores(bank, f if ix is None else f[ix], side, dev)
                        r[name] = (mx if name == "P1" else top).numpy()
                    del bank
            for r, (arm, role, src, ix) in zip(res, q):
                n = F_[(arm, src)]["n_clscat"].numpy()
                ix = np.arange(len(n)) if ix is None else ix
                r["A"] = -n[ix]
                for j, i in enumerate(ix):
                    m = meta[src][i]
                    rows.append((ds, cat, k, arm, role, m[0], m[1], m[2], float(r["P1"][j]), float(r["P2"][j]), float(r["A"][j])))
        del F_
        S1.log(f"{ds}/{cat}: xong {time.time() - tc:.0f}s (tổng {time.time() - t0:.0f}s)")
        pd.DataFrame(rows, columns=["ds", "cat", "split", "arm", "role", "img", "defect", "label", "P1", "P2", "A"]
                     ).to_csv(os.path.join(a.out, "interv.csv"), index=False, float_format="%.6g")
    S1.log("XONG")


if __name__ == "__main__":
    main()
