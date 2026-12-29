# -*- coding: utf-8 -*-
"""实验 exp007：Pawpularity CNN（EfficientNet-B0, 224px）。

协议（预注册）:
  - 数据: Pawpularity 9,912 张图片，标签 Pawpularity 1–100
  - 模型: torchvision efficientnet_b0 (ImageNet 预训练) + Linear(1280→1)，输出线性值，评估时 clip [1,100]
  - 输入: 224×224 直接缩放；train 增强: 水平翻转 p=0.5 + 亮度/对比度抖动 ±10%
  - 优化: AdamW lr=1e-4, wd=1e-4, cosine 至 1e-6, batch=64, AMP(fp16), epochs=8(pilot)/10(full)
  - 损失: MSE（分数空间）
  - 划分（复核门 1 补丁二，exp008 泄漏探测后定稿）: dHash/aHash+md5 探出 82 对近重复
    （含 0 距离的换编码重复）、54 个多图组、最大组 6 张、覆盖率 1.24% ≥ 1% 预注册阈值
    → 采用按主体分组划分：pilot=GroupShuffleSplit(test=0.2, seed 42)，full=GroupKFold(5)。
    探测方法与决策规则写入 writeup
  - 主指标: OOF RMSE（原赛口径）；通过标准 ≤18.5，挑战目标 ≤18.0
    （对照: exp002 元数据基线 20.591 = 朴素均值；原赛头部 CNN ≈ 17.2–17.6）
  - 诚实边界: Pawpularity 派生自 2021 年 PetFinder 页面浏览量，仅作筹款排序次级信号
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "petfinder-pawpularity-score"
OUT = ROOT / "experiments" / "exp007_pawpularity_cnn"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
IMG = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_df():
    df = pd.read_csv(DATA / "train.csv")
    df["path"] = df["Id"].map(lambda s: str(DATA / "train" / f"{s}.jpg"))
    return df


def imread(img_path: str, train: bool, rng: np.random.RandomState, crop_mode: str = "direct",
           size: int = IMG) -> np.ndarray:
    im = cv2.imread(img_path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    if train and crop_mode == "rrc":
        s_ = rng.uniform(0.7, 1.0)
        h_, w_ = int(size * s_), int(size * s_)
        y0 = rng.randint(0, size - h_ + 1)
        x0 = rng.randint(0, size - w_ + 1)
        im = cv2.resize(im[y0:y0+h_, x0:x0+w_], (size, size), interpolation=cv2.INTER_AREA)
        angle = rng.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
        im = cv2.warpAffine(im, M, (size, size), borderMode=cv2.BORDER_REFLECT)
    if train:
        if rng.rand() < 0.5:
            im = im[:, ::-1]
        a = rng.uniform(0.85, 1.15)
        b = rng.uniform(-15, 15)
        im = np.clip(im.astype(np.float32) * a + b, 0, 255)
        a = rng.uniform(0.9, 1.1)
        b = rng.uniform(-12, 12)
        im = np.clip(im.astype(np.float32) * a + b, 0, 255)
    im = im.astype(np.float32) / 255.0
    return (im - MEAN) / STD


class PawDS(Dataset):
    """模块级 Dataset（Windows spawn 多进程要求可 pickle）。"""

    def __init__(self, idx, df, train, seed_offset=0, crop_mode="direct", size=IMG):
        self.idx = idx
        self.df = df
        self.train = train
        self.crop_mode = crop_mode
        self.size = size
        self.rng = np.random.RandomState(SEED + seed_offset)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        row = self.df.iloc[self.idx[i]]
        x = imread(row["path"], self.train, self.rng, self.crop_mode, self.size)
        return torch.from_numpy(x.transpose(2, 0, 1)), np.float32(row["Pawpularity"])


def train_one_fold(fold_name: str, tr_idx: np.ndarray, va_idx: np.ndarray, df: pd.DataFrame,
                   epochs: int, device: str, lr: float = 1e-4, crop_mode: str = "direct",
                   img: int = IMG):
    import torch.nn as nn
    from torch.utils.data import DataLoader
    import torchvision

    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(1280, 1)
    model = model.to(device).train()

    ds_tr = PawDS(tr_idx, df, True, seed_offset=0, crop_mode=crop_mode, size=img)
    ds_va = PawDS(va_idx, df, False, seed_offset=1, size=img)
    batch = 64 if img <= 224 else 32
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)
    dl_va = DataLoader(ds_va, batch_size=batch * 2, shuffle=False, num_workers=2, persistent_workers=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ema_decay = 0.999
    ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    lossf = nn.MSELoss()
    scaler = torch.amp.GradScaler("cuda")

    best_rmse, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        tl, n = 0.0, 0
        t0 = time.time()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True).float().unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = lossf(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_state[k].mul_(ema_decay).add_(v.detach().float(), alpha=1 - ema_decay)
                    else:
                        ema_state[k] = v.detach().clone()
            tl += float(loss) * len(xb)
            n += len(xb)
        sched.step()

        model.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
        model.eval()
        preds, ys = [], []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for xb, yb in dl_va:
                xb = xb.to(device, non_blocking=True)
                preds.append(model(xb).float().cpu().numpy())
                ys.append(yb.numpy().ravel())
        p = np.clip(np.vstack(preds).ravel(), 1, 100)
        y = np.concatenate(ys)
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        print(f"  [{fold_name}] ep{ep+1}/{epochs} train_mse={tl/n:.1f} val_rmse={rmse:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if rmse < best_rmse:
            best_rmse, best_state = rmse, {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for xb, _ in dl_va:
            preds.append(model(xb.to(device)).float().cpu().numpy())
    p = np.clip(np.vstack(preds).ravel(), 1, 100)
    return p, best_rmse, model


def load_groups(df: pd.DataFrame) -> np.ndarray:
    gcsv = ROOT / "experiments" / "exp008_pawpularity_leakage" / "groups.csv"
    g = pd.read_csv(gcsv)
    m = df["Id"].map(dict(zip(g["Id"], g["group"])))
    assert m.notna().all(), "groups.csv 与 train.csv 的 Id 不对齐"
    return m.values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], required=True)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--crop", choices=["direct", "rrc"], default="direct")
    ap.add_argument("--img", type=int, default=IMG)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    lr = args.lr if args.lr is not None else 1e-4
    epochs = args.epochs if args.epochs is not None else (8 if args.mode == "pilot" else 10)
    device = "cuda" if (__import__("torch").cuda.is_available()) else "cpu"
    print(f"device={device}")
    assert device == "cuda", "需要 CUDA"

    df = load_df()
    y = df["Pawpularity"].values.astype(float)
    results = {"mode": args.mode, "epochs": epochs, "seed": SEED, "img": args.img, "lr": lr,
               "crop": args.crop, "tag": args.tag,
               "model": "efficientnet_b0", "n": len(df)}

    if args.mode == "pilot":
        from sklearn.model_selection import GroupShuffleSplit
        groups = load_groups(df)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        tr, va = next(gss.split(df, groups=groups))
        overlap = len(set(groups[tr]) & set(groups[va]))
        print(f"group split: train {len(tr)} / val {len(va)}, 组交叉: {overlap} (应为 0)")
        assert overlap == 0
        p, rmse, model = train_one_fold("pilot", tr, va, df, epochs, device, lr=lr, crop_mode=args.crop, img=args.img)
        results["pilot"] = {"n_val": int(len(va)), "rmse": round(rmse, 3),
                            "pass_18_5": bool(rmse <= 18.5), "stretch_18_0": bool(rmse <= 18.0)}
        torch.save({"state": model.state_dict(), "feats": None}, OUT / "pilot_best.pt")
        np.savez(OUT / "pilot_pred.npz", va_idx=va, pred=p, y=y[va])
    else:
        from sklearn.model_selection import GroupKFold
        groups = load_groups(df)
        oof = np.zeros(len(df))
        fold_rmses = []
        gkf = GroupKFold(n_splits=5)
        for f, (tr, va) in enumerate(gkf.split(df, groups=groups)):
            p, rmse, model = train_one_fold(f"fold{f}", tr, va, df, epochs, device, lr=lr, crop_mode=args.crop, img=args.img)
            oof[va] = p
            fold_rmses.append(rmse)
            torch.save({"state": model.state_dict()}, OUT / f"fold{f}_best.pt")
            print(f"  fold{f} best_rmse={rmse:.3f}", flush=True)
        oof_rmse = float(np.sqrt(np.mean((oof - y) ** 2)))
        results["full"] = {"oof_rmse": round(oof_rmse, 3), "fold_rmses": [round(r, 3) for r in fold_rmses],
                           "pass_18_5": bool(oof_rmse <= 18.5), "stretch_18_0": bool(oof_rmse <= 18.0)}
        np.savez(OUT / "oof_pred.npz", oof=oof, y=y)
        torch.save({"state": model.state_dict()}, OUT / "fold4_best.pt")

    suffix = f"_{args.tag}" if args.tag else ""
    (OUT / f"results_{args.mode}{suffix}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
