#!/usr/bin/env python3
"""Giai đoạn 2: cấu hình B = DINOv2 ViT-S/14 fine-tune bằng LeJEPA-PolarReg trên ảnh normal (tập fit),
điểm bất thường = độ lớn đầu ra projector (đuôi dưới), hiệu chuẩn theo chi_d lý thuyết vs conformal.

Giao thức (cố định trước khi chạy):
  * Cùng phép chia fit/calib/hold như giai đoạn 1 (seed 0, lần chia k = 0..K-1) -> so sánh theo cặp với A.
  * Projector như bài báo: đầu vào CLS của 2 block cuối ghép lại (768), MLP 2 lớp ẩn 2048 + BN + GELU, d = 256.
  * Fine-tune 4 block cuối + LayerNorm cuối + projector; 8 block đầu đóng băng (tránh quá khớp vài trăm ảnh).
  * Loss = alignment (Eq. 1) + Omega_PolarReg (Eq. 10), eta_u = 2, eta_rho = 3 (mặc định của bài).
  * 32 ảnh/batch x 4 view toàn cục 224px. Augmentation nhẹ: RandomResizedCrop [0.5,1], lật ngang,
    jitter sáng/tương phản 0.2. KHÔNG blur/grayscale/solarize (để encoder không bất biến với lỗi màu/độ nét).
  * AdamW: lr backbone 2e-5, projector 1e-3, wd 0.05, warmup 50 bước, cosine; AMP fp16.
  * Đánh giá ở các bước 100, 300, 1000 (cố định trước, không chọn theo test).
Đầu ra: scores2.csv (mỗi ảnh x lần chia x bước), diag2.csv (chẩn đoán phân phối rho), log.txt
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from polarreg import lejepa_polarreg_loss  # được nội tuyến khi đóng gói cho Kaggle
from run_stage1 import CATS, IMG, MEAN, STD, find_root, list_category, load_img, make_splits, log
import run_stage1 as S1

EVAL_STEPS = [100, 300, 1000]


class Projector(nn.Module):
    def __init__(self, din=768, h=2048, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, h), nn.BatchNorm1d(h), nn.GELU(),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.GELU(), nn.Linear(h, d))

    def forward(self, x):
        return self.net(x)


class Model(nn.Module):
    def __init__(self, n_train_blocks=4, mock=False):
        super().__init__()
        self.mock = mock
        if mock:
            self.stem = nn.Conv2d(3, 768, 56, 56)
        else:
            self.vit = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
            nb = len(self.vit.blocks)
            for p in self.vit.parameters():
                p.requires_grad = False
            for blk in self.vit.blocks[nb - n_train_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.vit.norm.parameters():
                p.requires_grad = True
        self.proj = Projector()

    def feats(self, x):
        if self.mock:
            f = self.stem(x).mean((2, 3))
            return f, f[:, :384], f[:, 384:]
        outs = self.vit.get_intermediate_layers(x, n=[10, 11], return_class_token=True, norm=False)
        (_, c10), (_, c11) = outs
        return torch.cat([c10, c11], -1), c10, c11

    def forward(self, x):
        f, c10, c11 = self.feats(x)
        return self.proj(f), f


# ----------------------------------------------------------------------------- augmentation trên GPU
def load_uint8(paths, size=256):
    a = [np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)) for p in paths]
    return torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8


def make_views(imgs, n_views, gen, scale=(0.5, 1.0), jitter=0.2):
    """imgs: b,3,H,W float [0,1] trên GPU -> b, v, 3, 224, 224 đã chuẩn hoá."""
    from torchvision.ops import roi_align
    b, _, H, W = imgs.shape
    dev = imgs.device
    n = b * n_views
    area = torch.empty(n).uniform_(*scale, generator=gen)
    logr = torch.empty(n).uniform_(math.log(3 / 4), math.log(4 / 3), generator=gen)
    r = torch.exp(logr)
    w = torch.clamp(torch.sqrt(area * r) * W, 8, W)
    h = torch.clamp(torch.sqrt(area / r) * H, 8, H)
    x0 = torch.rand(n, generator=gen) * (W - w)
    y0 = torch.rand(n, generator=gen) * (H - h)
    idx = torch.arange(b).repeat_interleave(n_views).float()
    boxes = torch.stack([idx, x0, y0, x0 + w, y0 + h], 1).to(dev)
    v = roi_align(imgs, boxes, output_size=(IMG, IMG), aligned=True)
    flip = (torch.rand(n, generator=gen) < 0.5).to(dev)
    v = torch.where(flip[:, None, None, None], v.flip(-1), v)
    br = (1 + (torch.rand(n, generator=gen) * 2 - 1) * jitter).to(dev)[:, None, None, None]
    ct = (1 + (torch.rand(n, generator=gen) * 2 - 1) * jitter).to(dev)[:, None, None, None]
    mean = v.mean((1, 2, 3), keepdim=True)
    v = ((v * br - mean) * ct + mean).clamp(0, 1)
    m = torch.tensor(MEAN, device=dev)[None, :, None, None]
    s = torch.tensor(STD, device=dev)[None, :, None, None]
    v = (v - m) / s
    return v.reshape(b, n_views, 3, IMG, IMG)


# ----------------------------------------------------------------------------- huấn luyện + đánh giá
@torch.no_grad()
def embed(model, paths, dev, bs=64):
    model.eval()
    R, N, N11 = [], [], []
    for i in range(0, len(paths), bs):
        x = torch.stack([load_img(p) for p in paths[i:i + bs]]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            u, f = model(x)
        R.append(u.float().norm(dim=-1).cpu()); N.append(f.float().norm(dim=-1).cpu())
        N11.append(f[:, 384:].float().norm(dim=-1).cpu())
    return torch.cat(R).numpy(), torch.cat(N).numpy(), torch.cat(N11).numpy()


def eff_rank(u):
    s = torch.linalg.svdvals(u - u.mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


def train_eval(cat, k, train, test, sp, a, dev):
    torch.manual_seed(1000 * k + 7)
    gen = torch.Generator().manual_seed(1000 * k + 7)
    model = Model(mock=a.mock).to(dev)
    bb = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("proj")]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr_bb}, {"params": model.proj.parameters(), "lr": a.lr_proj}],
                            weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    fit_imgs = load_uint8([train[i] for i in sp["fit"]]).to(dev)
    nfit = len(fit_imgs)
    bsz = min(a.batch, nfit)
    q_tr = np.concatenate([sp["calib"], sp["hold"]])
    roles = ["calib"] * len(sp["calib"]) + ["hold"] * len(sp["hold"])
    rows, diags = [], []
    t0 = time.time()
    for step in range(1, max(EVAL_STEPS) + 1):
        model.train()
        lr_s = min(1.0, step / 50) * 0.5 * (1 + math.cos(math.pi * step / (a.sched_total or max(EVAL_STEPS))))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * lr_s
        idx = torch.randperm(nfit, generator=gen)[:bsz].to(dev)
        views = make_views(fit_imgs[idx].float() / 255, a.views, gen)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            u, _ = model(views.reshape(-1, 3, IMG, IMG))
        u = u.float().reshape(bsz, a.views, -1)
        loss, parts = lejepa_polarreg_loss(u)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        if not torch.isfinite(loss):
            log(f"  {cat} k={k} bước {step}: loss không hữu hạn, dừng"); break
        if step in EVAL_STEPS:
            r_fit, _, _ = embed(model, [train[i] for i in sp["fit"]], dev)
            r_tr, n_tr, n11_tr = embed(model, [train[i] for i in q_tr], dev)
            r_te, n_te, n11_te = embed(model, [t["path"] for t in test], dev)
            with torch.no_grad():
                model.eval()
                x = torch.stack([load_img(train[i]) for i in sp["calib"]]).to(dev)
                uc, _ = model(x)
                er = eff_rank(uc.float())
            from scipy import stats
            d = 256
            yte = np.array([t["label"] for t in test])
            diags.append(dict(cat=cat, split=k, step=step, align=parts["align"], polarreg=parts["polarreg"],
                              rho_fit_mean=float(r_fit.mean()), sqrt_d=math.sqrt(d),
                              ks_fit=float(stats.kstest(r_fit, stats.chi(d).cdf).statistic),
                              ks_calib=float(stats.kstest(r_tr[:len(sp["calib"])], stats.chi(d).cdf).statistic),
                              eff_rank_calib=er, n_calib=len(sp["calib"]),
                              auroc_quick=float(S1.auroc(yte, -r_te)), sec=time.time() - t0))
            log(f"  {cat} k={k} bước {step}: align={parts['align']:.4f} pr={parts['polarreg']:.4f} "
                f"rho_fit={r_fit.mean():.2f}/√d={math.sqrt(d):.2f} KS_fit={diags[-1]['ks_fit']:.3f} "
                f"KS_cal={diags[-1]['ks_calib']:.3f} erank={er:.1f} AUROC(-rho)={diags[-1]['auroc_quick']:.3f} "
                f"({time.time() - t0:.0f}s)")
            for j, (ii, role) in enumerate(zip(q_tr, roles)):
                rows.append(dict(cat=cat, split=k, step=step, role=role, img=os.path.basename(train[ii]),
                                 defect="good", label=0, rho=float(r_tr[j]), n_clscat=float(n_tr[j]),
                                 n_cls11=float(n11_tr[j])))
            for j, t in enumerate(test):
                rows.append(dict(cat=cat, split=k, step=step, role="test",
                                 img=f"{t['defect']}/{os.path.basename(t['path'])}", defect=t["defect"],
                                 label=t["label"], rho=float(r_te[j]), n_clscat=float(n_te[j]),
                                 n_cls11=float(n11_te[j])))
    del model, opt, fit_imgs
    if dev == "cuda":
        torch.cuda.empty_cache()
    return rows, diags


def make_mock2(base):
    return S1.make_mock(base, n_train=40, n_test=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/stage2")
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--lr_bb", type=float, default=2e-5)
    ap.add_argument("--lr_proj", type=float, default=1e-3)
    ap.add_argument("--cats", default="all")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--eval_steps", default="")
    ap.add_argument("--splits", default="", help="vd 1,2: chỉ chạy các lần chia này")
    ap.add_argument("--sched_total", type=int, default=0, help="độ dài lịch cosine (0 = max eval step)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S1.LOG = open(os.path.join(a.out, "log.txt"), "a")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "args", vars(a))
    global EVAL_STEPS
    if a.eval_steps:
        EVAL_STEPS = [int(x) for x in a.eval_steps.split(",")]
    if a.mock:
        root = os.path.join(a.out, "mock_data"); cats = make_mock2(root)
    else:
        root = find_root(a.data); cats = CATS if a.cats == "all" else a.cats.split(",")
    import pandas as pd
    rows, diags = [], []
    t0 = time.time()
    for cat in cats:
        train, test = list_category(root, cat)
        splits = make_splits(len(train), 10, a.seed)[:a.K]  # trùng phép chia giai đoạn 1
        for k, sp in enumerate(splits):
            if a.splits and k not in [int(x) for x in a.splits.split(",")]:
                continue
            r, d = train_eval(cat, k, train, test, sp, a, dev)
            rows += r; diags += d
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "scores2.csv"), index=False)
            pd.DataFrame(diags).to_csv(os.path.join(a.out, "diag2.csv"), index=False)
        log(f"{cat} xong (tổng {time.time() - t0:.0f}s)")
    D = pd.DataFrame(diags)
    log("AUROC(-rho) trung bình theo bước:\n" + D.groupby("step").auroc_quick.mean().round(3).to_string())
    log("XONG", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
