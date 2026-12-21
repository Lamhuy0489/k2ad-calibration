#!/usr/bin/env python3
"""Giai đoạn 1: đối chứng A (chuẩn đặc trưng DINOv2, chưa fine-tune) + baseline PatchCore
+ hiệu chuẩn conformal trên MVTec AD.

Giao thức (cố định trước khi xem kết quả):
  * Mỗi category, ảnh train/good được chia ngẫu nhiên K lần: fit 60% / calib 20% / hold 20%.
      - fit  : thống kê chuẩn hoá cho điểm magnitude, memory bank của PatchCore
      - calib: ngưỡng conformal (p-value split-conformal)
      - hold : ảnh normal held-out, đổi chỗ được với calib -> đo FPR thực tế
  * Test chính thức (good + các loại lỗi) dùng cho AUROC và FPR/TPR tại ngưỡng.
  * Mọi điểm đều theo quy ước: càng lớn càng bất thường.

Đầu ra (trong --out):
  scores.csv     : mỗi dòng là một ảnh (vai trò calib/hold/test) x một lần chia, có mọi điểm
  pixel.json     : pixel-AUROC và PRO (chỉ lần chia 0)
  summary.json   : AUROC ảnh, AUROC theo loại lỗi, bảng hiệu chuẩn
  log.txt
"""
import argparse, glob, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}
ALPHAS = [0.01, 0.05, 0.10]
IMG = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

LOG = None
MASK_ANY = False  # VisA: mask lưu nhãn vùng (giá trị nhỏ), coi mọi giá trị > 0 là lỗi


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        LOG.write(s + "\n"); LOG.flush()


# ----------------------------------------------------------------------------- dữ liệu
MPDD_CATS = ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]


def find_root(base, anchor="bottle"):
    hits = glob.glob(os.path.join(base, "**", anchor, "train", "good"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"Không tìm thấy {anchor}/train/good dưới {base}")
    return os.path.dirname(os.path.dirname(os.path.dirname(sorted(hits, key=len)[0])))


def list_category(root, cat):
    train = sorted(glob.glob(os.path.join(root, cat, "train", "good", "*.png")))
    test = []
    tdir = os.path.join(root, cat, "test")
    for d in sorted(os.listdir(tdir)):
        for f in sorted(glob.glob(os.path.join(tdir, d, "*.png"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            m = None if d == "good" else os.path.join(root, cat, "ground_truth", d, stem + "_mask.png")
            test.append(dict(path=f, defect=d, label=int(d != "good"), mask=m))
    return train, test


VISA_CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
             "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
_VISA_META = {}


def find_root_visa(base):
    """VisA: thư mục chứa meta.json (split 1cls chính thức: train = normal, test = normal + anomaly)."""
    hits = [h for h in glob.glob(os.path.join(base, "**", "meta.json"), recursive=True)
            if os.path.isdir(os.path.join(os.path.dirname(h), "candle"))]
    if not hits:
        raise FileNotFoundError(f"Không tìm thấy VisA (meta.json) dưới {base}")
    root = os.path.dirname(sorted(hits, key=len)[0])
    _VISA_META[root] = json.load(open(os.path.join(root, "meta.json")))
    return root


def list_category_visa(root, cat):
    m = _VISA_META[root]
    train = sorted(os.path.join(root, x["img_path"]) for x in m["train"][cat] if x["anomaly"] == 0)
    test = []
    for x in sorted(m["test"][cat], key=lambda x: x["img_path"]):
        lab = int(x["anomaly"])
        test.append(dict(path=os.path.join(root, x["img_path"]), defect="bad" if lab else "good", label=lab,
                         mask=os.path.join(root, x["mask_path"]) if lab and x["mask_path"] else None))
    return train, test


def load_img(p):
    im = Image.open(p).convert("RGB").resize((IMG, IMG), Image.BICUBIC)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1))


def load_mask(p):
    if p is None or not os.path.exists(p):
        return np.zeros((IMG, IMG), dtype=bool)
    m = Image.open(p).convert("L").resize((IMG, IMG), Image.NEAREST)
    return np.asarray(m) > (0 if MASK_ANY else 127)


def make_splits(n, K, seed):
    out = []
    for k in range(K):
        rng = np.random.RandomState(seed * 1000 + k)
        idx = rng.permutation(n)
        a, b = int(round(0.6 * n)), int(round(0.8 * n))
        out.append(dict(fit=idx[:a], calib=idx[a:b], hold=idx[b:]))
    return out


# ----------------------------------------------------------------------------- backbone
class Dino:
    """DINOv2 ViT-S/14. Trả về CLS trước LayerNorm (block 10, 11), chuẩn sau LN,
    chuẩn từng patch trước LN (block 11) và đặc trưng patch sau LN (cho PatchCore-DINO)."""

    def __init__(self, dev, mock=False):
        self.dev, self.mock = dev, mock
        if mock:
            torch.manual_seed(0)
            self.proj = torch.randn(3 * 14 * 14, 384, device=dev) / 30
            self.norm = torch.nn.LayerNorm(384).to(dev)
            return
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
        self.norm = self.m.norm

    @torch.no_grad()
    def __call__(self, x):
        x = x.to(self.dev)
        if self.mock:
            p = F.unfold(x, 14, stride=14).transpose(1, 2)  # B,256,588
            t11 = p @ self.proj
            t10 = 0.9 * t11 + 0.1 * torch.tanh(t11)
            c11, c10 = t11.mean(1), t10.mean(1)
        else:
            outs = self.m.get_intermediate_layers(x, n=[10, 11], return_class_token=True, norm=False)
            (t10, c10), (t11, c11) = outs
        post = self.norm(t11)
        return dict(
            n_cls11=c11.norm(dim=-1).float().cpu(),
            n_clscat=torch.cat([c10, c11], -1).norm(dim=-1).float().cpu(),
            n_clspost=self.norm(c11).norm(dim=-1).float().cpu(),
            n_patch=t11.norm(dim=-1).float().cpu(),          # B,256
            f_patch=F.normalize(post, dim=-1).half().cpu(),   # B,256,384 (cosine, như AnomalyDINO)
        )


class WRN:
    """WideResNet-50 ImageNet, đặc trưng PatchCore (layer2+layer3, 28x28, 1024 chiều)."""

    def __init__(self, dev, mock=False):
        import torchvision
        w = None if mock else torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        m = torchvision.models.wide_resnet50_2(weights=w).to(dev).eval()
        self.m, self.dev = m, dev

    @torch.no_grad()
    def __call__(self, x):
        m = self.m
        x = x.to(self.dev)
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        l2 = m.layer2(m.layer1(x))
        l3 = m.layer3(l2)
        l2 = F.avg_pool2d(l2, 3, 1, 1)
        l3 = F.avg_pool2d(l3, 3, 1, 1)
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], 1)  # B,1536,28,28
        B, C, H, W = f.shape
        f = f.permute(0, 2, 3, 1).reshape(B, H * W, C)
        f = F.adaptive_avg_pool1d(f, 1024)  # PatchCore: gộp kênh về 1024
        return dict(f_wrn=f.half().cpu())


def extract(paths, models, bs):
    acc = {}
    for i in range(0, len(paths), bs):
        x = torch.stack([load_img(p) for p in paths[i:i + bs]])
        for m in models:
            for k, v in m(x).items():
                acc.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in acc.items()}


# ----------------------------------------------------------------------------- PatchCore
def greedy_coreset(X, ratio, dev, proj_dim=128, seed=0):
    n = X.shape[0]
    k = max(1, int(n * ratio))
    g = torch.Generator(device="cpu").manual_seed(seed)
    P = torch.randn(X.shape[1], proj_dim, generator=g).to(dev)
    Z = X.to(dev).float() @ P
    sel = [int(torch.randint(n, (1,), generator=g))]
    d = torch.cdist(Z, Z[sel[-1]:sel[-1] + 1]).squeeze(1)
    for _ in range(k - 1):
        i = int(torch.argmax(d))
        sel.append(i)
        d = torch.minimum(d, torch.cdist(Z, Z[i:i + 1]).squeeze(1))
    return X[torch.tensor(sel)]


def nn_dist(Q, bank, dev, chunk=None):
    """Khoảng cách Euclid tới láng giềng gần nhất trong bank. Q: N,D.
    chunk tự co theo kích thước bank để ma trận khoảng cách (chunk x M, fp32) ≤ ~1.6 GB."""
    dt = torch.float16 if str(dev).startswith("cuda") else torch.float32
    B = bank.to(dev, dt)
    if chunk is None:
        chunk = int(min(4096, max(128, 4e8 // B.shape[0])))
    b2 = (B.float() ** 2).sum(1)
    out = []
    for i in range(0, Q.shape[0], chunk):
        q = Q[i:i + chunk].to(dev, dt)
        d2 = (q.float() ** 2).sum(1, keepdim=True) - 2 * (q @ B.T).float() + b2[None]
        out.append(d2.min(1).values.clamp_min(0).sqrt().cpu())
    return torch.cat(out)


def build_bank(feat_bank, dev, coreset):
    bank = feat_bank.reshape(-1, feat_bank.shape[-1])
    if coreset < 1.0:
        bank = greedy_coreset(bank, coreset, dev)
    return bank.to(dev)


def patchcore_scores(bank, feat_query, side, dev):
    """bank: M,D (đã dựng); feat_query: N_img, P, D. Trả về (max patch, top1%, bản đồ patch)."""
    n, P, D = feat_query.shape
    d = nn_dist(feat_query.reshape(-1, D), bank, dev).reshape(n, P)
    k = max(1, int(math.ceil(0.01 * P)))
    top = d.topk(k, dim=1).values.mean(1)
    return d.max(1).values, top, d.reshape(n, side, side)


# ----------------------------------------------------------------------------- metric
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def conformal_p(cal, s):
    """p-value split-conformal: (1 + #{cal >= s}) / (n+1). Điểm lớn = bất thường."""
    cal = np.sort(np.asarray(cal, dtype=np.float64))
    n = len(cal)
    ge = n - np.searchsorted(cal, np.asarray(s, dtype=np.float64), side="left")
    return (1.0 + ge) / (n + 1.0)


def upsample_maps(m, sigma=4):
    from scipy.ndimage import gaussian_filter
    t = F.interpolate(m[:, None].float(), size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0].numpy()
    return np.stack([gaussian_filter(a, sigma) for a in t])


def pixel_metrics(maps, masks, fpr_lim=0.3, n_th=200):
    from sklearn.metrics import roc_auc_score
    from skimage.measure import label
    y = masks.reshape(-1)
    if y.sum() == 0:
        return dict(pixel_auroc=float("nan"), pro=float("nan"))
    pa = float(roc_auc_score(y, maps.reshape(-1)))
    # PRO: trung bình overlap theo từng vùng lỗi liên thông, tích phân tới FPR = 0.3, chuẩn hoá.
    # Vector hoá: gán mỗi vùng một id duy nhất, overlap = bincount(id[pixel vượt ngưỡng]) / kích thước vùng.
    reg = np.zeros(masks.shape, dtype=np.int32)
    nxt = 0
    for i in range(len(masks)):
        if masks[i].any():
            lab = label(masks[i], connectivity=2)
            reg[i][lab > 0] = lab[lab > 0] + nxt
            nxt += lab.max()
    size = np.bincount(reg.ravel(), minlength=nxt + 1)[1:].astype(np.float64)
    neg = ~masks
    nneg = neg.sum()
    ths = np.quantile(maps[neg], np.linspace(1.0, 1.0 - fpr_lim - 0.02, n_th))
    fprs, pros = [], []
    for t in ths:
        b = maps >= t
        fprs.append((b & neg).sum() / nneg)
        pros.append(np.mean(np.bincount(reg[b], minlength=nxt + 1)[1:] / size))
    fprs, pros = np.array(fprs), np.array(pros)
    o = np.argsort(fprs)
    fprs, pros = fprs[o], pros[o]
    keep = fprs <= fpr_lim
    f, p = fprs[keep], pros[keep]
    if len(f) < 2:
        return dict(pixel_auroc=pa, pro=float("nan"))
    if f[-1] < fpr_lim:
        f = np.append(f, fpr_lim); p = np.append(p, p[-1])
    pro = float(np.trapezoid(p, f) / fpr_lim) if hasattr(np, "trapezoid") else float(np.trapz(p, f) / fpr_lim)
    return dict(pixel_auroc=pa, pro=pro)


# ----------------------------------------------------------------------------- điểm magnitude
def robust_z(x, ref):
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826 + 1e-8
    return (x - med) / mad


def magnitude_scores(fe, fit_idx, idx):
    """Các điểm từ chuẩn đặc trưng; thống kê chuẩn hoá chỉ lấy từ tập fit."""
    out = {}
    for key, name in [("n_cls11", "cls11"), ("n_clscat", "clscat"), ("n_clspost", "clspost")]:
        v = fe[key].numpy()
        z = robust_z(v[idx], v[fit_idx])
        out[f"A_{name}_neg"] = -v[idx]          # đuôi dưới, như bài PolarReg
        out[f"A_{name}_pos"] = v[idx]           # đuôi trên
        out[f"A_{name}_abs"] = np.abs(z)        # hai phía
    P = fe["n_patch"].numpy()  # N,256
    mu = P[fit_idx].mean(0); sd = P[fit_idx].std(0) + 1e-6
    Z = (P[idx] - mu) / sd
    out["A_patch_maxabsz"] = np.abs(Z).max(1)
    out["A_patch_maxlowz"] = (-Z).max(1)
    out["A_patch_maxhighz"] = Z.max(1)
    return out, Z


# ----------------------------------------------------------------------------- mock
def make_mock(base, n_train=30, n_test=12):
    rng = np.random.RandomState(0)
    for cat in ["bottle", "carpet"]:
        for sub, n in [("train/good", n_train), ("test/good", n_test // 2), ("test/crack", n_test // 2)]:
            os.makedirs(os.path.join(base, cat, sub), exist_ok=True)
            for i in range(n):
                a = (rng.rand(64, 64, 3) * 60 + 100).astype(np.uint8)
                if "crack" in sub:
                    a[20:40, 20:40] = 255
                    os.makedirs(os.path.join(base, cat, "ground_truth", "crack"), exist_ok=True)
                    m = np.zeros((64, 64), np.uint8); m[20:40, 20:40] = 255
                    Image.fromarray(m).save(os.path.join(base, cat, "ground_truth", "crack", f"{i:03d}_mask.png"))
                Image.fromarray(a).save(os.path.join(base, cat, sub, f"{i:03d}.png"))
    return ["bottle", "carpet"]


# ----------------------------------------------------------------------------- main
def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/stage1")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--coreset", type=float, default=1.0)  # 1.0 = bank đầy đủ (PatchCore-100%)
    ap.add_argument("--cats", default="all")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--dataset", default="mvtec", choices=["mvtec", "visa", "mpdd"])
    a = ap.parse_args()
    global MASK_ANY, list_category
    if a.dataset == "visa":
        MASK_ANY = True
        list_category = list_category_visa

    os.makedirs(a.out, exist_ok=True)
    LOG = open(os.path.join(a.out, "log.txt"), "a")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    log("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")

    if a.mock and a.dataset == "mvtec":
        root = os.path.join(a.out, "mock_data")
        cats = make_mock(root)
    elif a.dataset == "visa":
        root = find_root_visa(a.data)
        cats = VISA_CATS if a.cats == "all" else a.cats.split(",")
    elif a.dataset == "mpdd":  # cùng định dạng thư mục với MVTec AD
        root = find_root(a.data, "bracket_black")
        cats = MPDD_CATS if a.cats == "all" else a.cats.split(",")
    else:
        root = find_root(a.data)
        cats = CATS if a.cats == "all" else a.cats.split(",")
    log("root", root, "cats", cats, "args", vars(a))

    dino, wrn = Dino(dev, a.mock), WRN(dev, a.mock)
    import pandas as pd
    rows, pixel = [], {}
    t0 = time.time()
    for cat in cats:
        tc = time.time()
        train, test = list_category(root, cat)
        tr = extract(train, [dino, wrn], a.bs)
        te = extract([t["path"] for t in test], [dino, wrn], a.bs)
        log(f"{cat}: train={len(train)} test={len(test)} trích đặc trưng {time.time() - tc:.0f}s")
        ylab = np.array([t["label"] for t in test]); defects = [t["defect"] for t in test]
        splits = make_splits(len(train), a.K, a.seed)
        for k, sp in enumerate(splits):
            fit, cal, hold = sp["fit"], sp["calib"], sp["hold"]
            # --- magnitude: tính trên train (calib/hold) và test, chuẩn hoá theo fit
            sc_tr, _ = magnitude_scores(tr, fit, np.concatenate([cal, hold]))
            all_fe = {key: torch.cat([tr[key], te[key]]) for key in ["n_cls11", "n_clscat", "n_clspost", "n_patch"]}
            te_idx = np.arange(len(train), len(train) + len(test))
            sc_te, Zte = magnitude_scores(all_fe, fit, te_idx)
            # --- PatchCore WRN (coreset) và PatchCore-DINO (bank đầy đủ, cosine trên đặc trưng chuẩn hoá)
            q_tr = np.concatenate([cal, hold])
            pc = {}
            for name, key, side, cs in [("P1_wrn", "f_wrn", 28, a.coreset), ("P2_dino", "f_patch", 16, 1.0)]:
                bank = build_bank(tr[key][fit], dev, cs)
                s_max_tr, s_top_tr, _ = patchcore_scores(bank, tr[key][q_tr], side, dev)
                s_max_te, s_top_te, m_te = patchcore_scores(bank, te[key], side, dev)
                del bank
                pc[name] = (s_max_tr.numpy(), s_top_tr.numpy(), s_max_te.numpy(), s_top_te.numpy(), m_te)
            if k == 0 or k == a.K - 1:
                log(f"  {cat} split {k} xong ({time.time() - tc:.0f}s)")
            # --- gom dòng
            roles = ["calib"] * len(cal) + ["hold"] * len(hold)
            for j, (ii, role) in enumerate(zip(q_tr, roles)):
                r = dict(cat=cat, split=k, role=role, img=os.path.basename(train[ii]), defect="good", label=0)
                for s, v in sc_tr.items():
                    r[s] = float(v[j])
                for name, (mtr, ttr, _, _, _) in pc.items():
                    r[f"{name}_max"] = float(mtr[j]); r[f"{name}_top1"] = float(ttr[j])
                rows.append(r)
            for j, t in enumerate(test):
                r = dict(cat=cat, split=k, role="test", img=f"{t['defect']}/{os.path.basename(t['path'])}",
                         defect=t["defect"], label=t["label"])
                for s, v in sc_te.items():
                    r[s] = float(v[j])
                for name, (_, _, mte, tte, _) in pc.items():
                    r[f"{name}_max"] = float(mte[j]); r[f"{name}_top1"] = float(tte[j])
                rows.append(r)
            # --- pixel metric chỉ ở lần chia 0
            if k == 0:
                masks = np.stack([load_mask(t["mask"]) for t in test])
                pixel[cat] = {}
                maps = {"P1_wrn": pc["P1_wrn"][4], "P2_dino": pc["P2_dino"][4],
                        "A_patch_absz": torch.from_numpy(np.abs(Zte)).reshape(-1, 16, 16)}
                for name, m in maps.items():
                    pixel[cat][name] = pixel_metrics(upsample_maps(m), masks)
                log(f"  {cat} pixel:", json.dumps({n: {kk: round(vv, 3) for kk, vv in d.items()} for n, d in pixel[cat].items()}))
        del tr, te
        if dev == "cuda":
            torch.cuda.empty_cache()
        log(f"{cat} xong sau {time.time() - tc:.0f}s (tổng {time.time() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "scores.csv"), index=False)
        json.dump(pixel, open(os.path.join(a.out, "pixel.json"), "w"), indent=1)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "scores.csv"), index=False)
    summary = summarize(df)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("XONG. tổng", f"{time.time() - t0:.0f}s")
    print_brief(summary)


def score_cols(df):
    return [c for c in df.columns if c.startswith(("A_", "P1_", "P2_"))]


def summarize(df):
    cols = score_cols(df)
    out = dict(image_auroc={}, defect_auroc={}, calibration={}, n_calib={})
    for cat, g in df.groupby("cat"):
        n_cal = int((g[(g.split == 0)].role == "calib").sum())
        # p-value conformal nhỏ nhất đạt được là 1/(n+1): với alpha < 1/(n+1) không bao giờ bác bỏ được
        out["n_calib"][cat] = dict(n=n_cal, min_alpha=1.0 / (n_cal + 1))
        te = g[g.role == "test"]
        out["image_auroc"][cat] = {}
        out["defect_auroc"][cat] = {}
        for c in cols:
            v = [auroc(s.label, s[c]) for _, s in te.groupby("split")]
            out["image_auroc"][cat][c] = [float(np.mean(v)), float(np.std(v))]
            out["defect_auroc"][cat][c] = {}
            for d in sorted(set(te.defect) - {"good"}):
                sub = te[te.defect.isin(["good", d])]
                v = [auroc(s.label, s[c]) for _, s in sub.groupby("split")]
                out["defect_auroc"][cat][c][d] = float(np.mean(v))
    # hiệu chuẩn: ngưỡng conformal từ calib, đo FPR trên hold và test-good, TPR trên test lỗi
    for c in cols:
        out["calibration"][c] = {}
        for al in ALPHAS:
            fh, ft, tp = [], [], []
            for (cat, k), g in df.groupby(["cat", "split"]):
                cal = g[g.role == "calib"][c].values
                p_h = conformal_p(cal, g[g.role == "hold"][c].values)
                te = g[g.role == "test"]
                p_t = conformal_p(cal, te[c].values)
                fh.append(np.mean(p_h <= al))
                ft.append(np.mean(p_t[te.label.values == 0] <= al))
                tp.append(np.mean(p_t[te.label.values == 1] <= al))
            out["calibration"][c][str(al)] = dict(fpr_hold=float(np.mean(fh)), fpr_testgood=float(np.mean(ft)),
                                                  tpr_test=float(np.mean(tp)))
    return out


def print_brief(s):
    cats = sorted(s["image_auroc"])
    cols = list(s["image_auroc"][cats[0]])
    log("AUROC ảnh trung bình 15 category:")
    for c in cols:
        m = np.mean([s["image_auroc"][k][c][0] for k in cats])
        mt = np.mean([s["image_auroc"][k][c][0] for k in cats if k in TEXTURES] or [np.nan])
        mo = np.mean([s["image_auroc"][k][c][0] for k in cats if k not in TEXTURES] or [np.nan])
        cal = s["calibration"][c]["0.05"]
        log(f"  {c:22s} all={m:.3f} texture={mt:.3f} object={mo:.3f} | α=5%: FPR_hold={cal['fpr_hold']:.3f} "
            f"FPR_test={cal['fpr_testgood']:.3f} TPR={cal['tpr_test']:.3f}")


if __name__ == "__main__":
    main()
