# -*- coding: utf-8 -*-
"""exp009：M1 triage 部署模型导出 + 轻量化 OOF 复测。

- 部署配置: 400 树/31 叶（浏览器体积友好），特征集 = exp006 胜者 20 特征
- 预注册判据: OOF kappa 相比 exp004 的 600/63（0.2628）下降 ≤ 0.005 才采用部署版，
  否则保留 600/63（体积代价如实报告）
- 产出: app/mvp/m1_triage.onnx + feature_order.json + oof 复测数字
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import load_train  # noqa: E402

OUT = ROOT / "experiments" / "exp009_m1_deploy_export"
APP = ROOT / "app" / "mvp"
APP.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "experiments" / "exp006_feature_ablation" / "features_cache_best.csv"
SEED = 42


def oof_kappa(n_estimators, num_leaves, X, y, groups):
    oof = np.zeros(len(y), dtype=int)
    gkf = GroupKFold(n_splits=5)
    for f, (tr, va) in enumerate(gkf.split(X, y, groups)):
        m = lgb.LGBMClassifier(objective="multiclass", num_class=5,
                               n_estimators=n_estimators, learning_rate=0.05,
                               num_leaves=num_leaves, feature_fraction=0.9,
                               bagging_fraction=0.9, bagging_freq=1,
                               min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                               random_state=SEED + f, verbose=-1)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_)
    return float(cohen_kappa_score(y, oof, weights="quadratic"))


def main():
    df = load_train()
    y = df["AdoptionSpeed"].values
    groups = df["RescuerID"].values
    X = pd.read_csv(CACHE, index_col=0)
    feats = list(X.columns)

    k_ref = 0.2628  # exp004 600/63
    k_deploy = oof_kappa(400, 31, X, y, groups)
    delta = k_ref - k_deploy
    print(f"kappa deploy(400/31)={k_deploy:.4f} vs ref(600/63)={k_ref:.4f} delta={delta:.4f}")
    results = {"kappa_deploy": round(k_deploy, 4), "kappa_ref": k_ref,
               "delta": round(delta, 4),
               "decision": "deploy 400/31" if delta <= 0.005 else "keep 600/63"}

    model = lgb.LGBMClassifier(objective="multiclass", num_class=5,
                               n_estimators=400, num_leaves=31, learning_rate=0.05,
                               feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                               min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                               random_state=SEED, verbose=-1)
    model.fit(X, y)

    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    import onnx
    onnx_model = convert_lightgbm(
        model.booster_, initial_types=[("float_input", FloatTensorType([None, len(feats)]))],
        zipmap=False, target_opset=15)
    onnx.save(onnx_model, str(APP / "m1_triage.onnx"))
    (APP / "m1_feature_order.json").write_text(json.dumps(feats), encoding="utf-8")
    results["onnx_kb"] = round((APP / "m1_triage.onnx").stat().st_size / 1024)

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
