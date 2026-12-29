# -*- coding: utf-8 -*-
"""实验 exp007b：预训练特征 + 线性头（借鉴 Pawpularity 1st place Part-1）。

协议（预注册）:
  - 动机: 1st place 证明"预训练模型特征 + SVR"不做微调即可达 17.56–17.9（大骨干）。
    我们验证部署友好版: torchvision efficientnet_b0 (IMAGENET1K_V1) 的 1000 维
    ImageNet logits 作为特征 → RidgeCV / LightGBM 回归头
  - 特征: 224px 推理一次前向，全图 9,912 × 1000
  - 划分: GroupKFold(5) by exp008 近重复主体分组（与 exp007 一致）
  - 指标: OOF RMSE（对照: 朴素均值 20.591；微调 B0 试点 19.21–19.30）
  - 决策规则: 若本实验 RMSE < 微调路线，M2 采用"特征+线性头"为部署主模型，
    微调模型作为可组合的第二成员
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "petfinder-pawpularity-score"
OUT = ROOT / "experiments" / "exp007c_pretrained_384tta"
OUT.mkdir(parents=True, exist_ok=True)
IMG = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def main():
    import cv2
    import torchvision

    df = pd.read_csv(DATA / "train.csv")
    y = df["Pawpularity"].values.astype(float)
    groups = pd.read_csv(ROOT / "experiments" / "exp008_pawpularity_leakage" / "groups.csv")
    gmap = df["Id"].map(dict(zip(groups["Id"], groups["group"]))).values
    print(f"n={len(df)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").to(device).eval()
    mean_t = torch.from_numpy(MEAN).view(3, 1, 1)
    std_t = torch.from_numpy(STD).view(3, 1, 1)

    feats = np.zeros((len(df), 1000), dtype=np.float32)  # hflip TTA 平均
    t0 = time.time()
    B = 128
    with torch.no_grad():
        for s in range(0, len(df), B):
            batch = []
            for p in df["Id"].iloc[s:s+B]:
                im = cv2.imread(str(DATA / "train" / f"{p}.jpg"))
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                im = (im - MEAN) / STD
                batch.append(torch.from_numpy(im.transpose(2, 0, 1)))
            x = torch.stack(batch).to(device)
            f = model(x)  # 分类头 logits (1000)
            f2 = model(x.flip(-1))  # hflip TTA
            feats[s:s+len(batch)] = ((f + f2) / 2).float().cpu().numpy()
            if (s // B) % 10 == 0:
                print(f"  {s+len(batch)}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"feature extraction done: {feats.shape} in {time.time()-t0:.0f}s")

    results = {"n": len(df), "feat": "effb0_imagenet_logits_1000_hflip_tta", "img": IMG,
               "protocol": "GroupKFold(5) by exp008 groups"}

    oof_ridge = np.zeros(len(df))
    gkf = GroupKFold(n_splits=5)
    for f, (tr, va) in enumerate(gkf.split(feats, y, groups=gmap)):
        r = RidgeCV(alphas=[1e2, 1e3, 3e3, 1e4, 3e4, 1e5])
        r.fit(feats[tr], y[tr])
        oof_ridge[va] = r.predict(feats[va])
        print(f"  ridge fold{f} alpha={r.alpha_:.0f}")
    results["ridge"] = {"rmse": round(float(np.sqrt(mean_squared_error(y, oof_ridge))), 3),
                        "mae": round(float(mean_absolute_error(y, oof_ridge)), 3)}

    import lightgbm as lgb
    oof_lgb = np.zeros(len(df))
    for f, (tr, va) in enumerate(gkf.split(feats, y, groups=gmap)):
        m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=63,
                              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                              min_child_samples=20, reg_alpha=0.1, reg_lambda=0.1,
                              random_state=42 + f, verbose=-1)
        m.fit(feats[tr], y[tr])
        oof_lgb[va] = m.predict(feats[va], num_iteration=m.best_iteration_)
        print(f"  lgb fold{f}")
    results["lgb"] = {"rmse": round(float(np.sqrt(mean_squared_error(y, oof_lgb))), 3),
                      "mae": round(float(mean_absolute_error(y, oof_lgb)), 3)}

    results["references"] = {"naive_mean": 20.591, "finetuned_b0_pilot_best": 19.211,
                             "1st_place_single_svr_big_backbone": 17.56, "1st_place_final_ensemble": 16.818}
    best_name = min(("ridge", "lgb"), key=lambda k: results[k]["rmse"])
    results["best_head"] = best_name

    np.savez(OUT / "oof_pred.npz", oof_ridge=oof_ridge, oof_lgb=oof_lgb, y=y)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
