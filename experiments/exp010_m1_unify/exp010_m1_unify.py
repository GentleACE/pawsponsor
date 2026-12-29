# -*- coding: utf-8 -*-
"""实验 exp010：M1 口径统一 + Ridge 头部署导出（回应用户复核意见）。

三项任务:
  A. 0.2947 之谜: LGBMClassifier 400/31 vs 600/63 的 GroupKFold kappa 对比——
     验证"小容量在分组口径下泛化更好"假设
  B. 协议对齐: 部署模型改为协议胜者（回归打分）。LGBMRegressor 400/31 与 600/63
     的 OOF P@100（全局排序口径）+ Spearman 对比，导出 400/31 回归版 ONNX
  C. M2 头瘦身: Ridge 全量拟合（alpha 沿用 exp007c CV 选择），导出 coef JSON
     （JS 点积推理，替代 7MB LGBM ONNX；OOF 18.291 vs 18.255，差 0.036）

特征: B0@384 + hflip TTA logits（与 exp007c 一致），本次落盘缓存防重复计算。
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, roc_auc_score, cohen_kappa_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import load_train  # noqa: E402

DATA_PAW = ROOT / "data" / "petfinder-pawpularity-score"
CACHE = ROOT / "experiments" / "exp006_feature_ablation" / "features_cache_best.csv"
FCACHE = ROOT / "experiments" / "exp010_m1_unify" / "features_384tta.csv"
OUT = ROOT / "experiments" / "exp010_m1_unify"
APP = ROOT / "app" / "mvp"
OUT.mkdir(parents=True, exist_ok=True)
APP.mkdir(parents=True, exist_ok=True)
IMG = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SEED = 42


def extract_features():
    if FCACHE.exists():
        F = pd.read_csv(FCACHE, index_col=0)
        return F.values, list(F.index)
    dfp = pd.read_csv(DATA_PAW / "train.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").to(device).eval()
    F = np.zeros((len(dfp), 1000), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(dfp), 96):
            batch = []
            for pid in dfp["Id"].iloc[s:s+96]:
                im = cv2.imread(str(DATA_PAW / "train" / f"{pid}.jpg"))
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                im = (im - MEAN) / STD
                batch.append(torch.from_numpy(im.transpose(2, 0, 1)))
            x = torch.stack(batch).to(device)
            f1 = model(x); f2 = model(x.flip(-1))
            F[s:s+len(batch)] = ((f1 + f2) / 2).float().cpu().numpy()
            if (s // 96) % 15 == 0:
                print(f"  feats {s+len(batch)}/{len(dfp)} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(F, index=dfp["Id"]).to_csv(FCACHE)
    print(f"features cached -> {FCACHE}")
    return F, list(dfp["Id"])


def p_at_k(score, urgent, k):
    idx = np.argsort(-score)[:k]
    return float(urgent[idx].mean())


def main():
    import lightgbm as lgb
    results = {}

    # ---------- A/B: Pawpularity 特征（M2 Ridge 头）----------
    F, ids = extract_features()
    dfp = pd.read_csv(DATA_PAW / "train.csv")
    assert list(dfp["Id"]) == ids
    yp = dfp["Pawpularity"].values.astype(float)
    gpaw = pd.read_csv(ROOT / "experiments" / "exp008_pawpularity_leakage" / "groups.csv")
    gpaw_map = dfp["Id"].map(dict(zip(gpaw["Id"], gpaw["group"]))).values

    ridge_cv = RidgeCV(alphas=[1e2, 1e3, 3e3, 1e4, 3e4, 1e5])
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(yp))
    for f, (tr, va) in enumerate(gkf.split(F, yp, groups=gpaw_map)):
        ridge_cv.fit(F[tr], yp[tr])
        oof[va] = ridge_cv.predict(F[va])
    rmse_cv = float(np.sqrt(mean_squared_error(yp, oof)))
    alpha_used = float(ridge_cv.alpha_)
    ridge_full = RidgeCV(alphas=[alpha_used])
    ridge_full.fit(F, yp)
    coef_json = {"alpha": alpha_used, "intercept": float(ridge_full.intercept_),
                 "coef": [round(float(c), 6) for c in ridge_full.coef_]}
    (APP / "m2_ridge_head.json").write_text(json.dumps(coef_json), encoding="utf-8")
    results["m2_ridge"] = {"oof_rmse": round(rmse_cv, 3), "alpha": alpha_used,
                           "coef_json_kb": round((APP / "m2_ridge_head.json").stat().st_size / 1024, 1)}

    # ---------- B: M1 回归打分 400/31 vs 600/63（协议口径 P@100）----------
    df = load_train()
    y = df["AdoptionSpeed"].values
    urgent = (y >= 3).astype(int)
    groups = df["RescuerID"].values
    X = pd.read_csv(CACHE, index_col=0)

    def oof_reg(n_est, leaves):
        o = np.zeros(len(y))
        gkf2 = GroupKFold(n_splits=5)
        for f, (tr, va) in enumerate(gkf2.split(X, y, groups=groups)):
            m = lgb.LGBMRegressor(n_estimators=n_est, learning_rate=0.05, num_leaves=leaves,
                                  feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                                  min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                                  random_state=SEED + f, verbose=-1)
            m.fit(X.iloc[tr], y[tr])
            o[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_)
        return o

    for tag, (ne, nl) in {"reg_400_31": (400, 31), "reg_600_63": (600, 63)}.items():
        o = oof_reg(ne, nl)
        results[tag] = {
            "p_at_100": round(p_at_k(o, urgent, 100), 4),
            "auc": round(float(roc_auc_score(urgent, o)), 4),
            "spearman": round(float(spearmanr(o, y).statistic), 4),
        }
        print(f"{tag}: {results[tag]}", flush=True)

    # ---------- A: 分类器容量消融（0.2947 之谜）----------
    def oof_cls(n_est, leaves):
        o = np.zeros(len(y), dtype=int)
        gkf2 = GroupKFold(n_splits=5)
        for f, (tr, va) in enumerate(gkf2.split(X, y, groups=groups)):
            m = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=n_est,
                                   learning_rate=0.05, num_leaves=leaves, feature_fraction=0.9,
                                   bagging_fraction=0.9, bagging_freq=1, min_child_samples=30,
                                   reg_alpha=0.1, reg_lambda=0.1, random_state=SEED + f, verbose=-1)
            m.fit(X.iloc[tr], y[tr])
            o[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_)
        return o

    for tag, (ne, nl) in {"cls_400_31": (400, 31), "cls_600_63": (600, 63)}.items():
        o = oof_cls(ne, nl)
        results[tag] = {"kappa_qw": round(float(cohen_kappa_score(y, o, weights="quadratic")), 4)}
        print(f"{tag}: kappa={results[tag]['kappa_qw']}", flush=True)

    # ---------- 导出: 回归版 400/31 部署 ONNX（协议胜者）----------
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                          min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                          random_state=SEED, verbose=-1)
    m.fit(X, y)
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    import onnx
    onnx_model = convert_lightgbm(
        m.booster_, initial_types=[("float_input", FloatTensorType([None, len(X.columns)]))],
        zipmap=False, target_opset=15)
    onnx.save(onnx_model, str(APP / "m1_triage.onnx"))
    results["m1_deploy"] = {"type": "LGBMRegressor 400/31", "onnx_kb": round((APP / "m1_triage.onnx").stat().st_size / 1024),
                            "features": list(X.columns)}

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
