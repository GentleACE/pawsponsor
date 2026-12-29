"""exp013: M1 部署模型稳健性三验（复核门 2 前置）

协议（先于结果固定）：
1. ONNX 对齐校验：重训 exp010 同配置全量 LGBMRegressor(400/31, seed=42)，
   Python predict vs ONNX Runtime 全量 14,993 行，max|Δpred| 应 < 1e-4。
2. RidgeCV alpha 稳定性：M2 头 5 折各自选出的 alpha 是否一致（回应"alpha_used
   取最后一折"的质疑；部署头为全量 fit，alpha 代表性取决于折间一致性）。
3. P@100 seed 稳健性：reg_400_31 vs reg_600_63 各 3 个 seed（bagging 随机性），
   若 400/31 的 P@100 均值优势方向稳定，则"小容量胜出"结论可写入 writeup。
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp013_m1_robustness"
OUT.mkdir(parents=True, exist_ok=True)
APP = ROOT / "app" / "mvp"
SEED = 42

results = {}

# ---------- 1. ONNX 对齐校验 ----------
import lightgbm as lgb

df = pd.read_csv(ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv")
X = pd.read_csv(ROOT / "experiments" / "exp006_feature_ablation" / "features_cache_best.csv", index_col=0)
# 缓存按 train.csv 行序生成（与 exp010 同口径，行位置对齐）
assert len(X) == len(df) == 14993
y = df["AdoptionSpeed"].values.astype(float)

m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                      feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                      min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                      random_state=SEED, verbose=-1)
m.fit(X, y)
p_py = m.predict(X)

import onnxruntime as ort
sess = ort.InferenceSession(str(APP / "m1_triage.onnx"), providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name
p_onnx = np.concatenate([sess.run(None, {name: X.iloc[i:i+512].values.astype(np.float32)})[0].ravel()
                         for i in range(0, len(X), 512)])
diff = float(np.max(np.abs(p_py - p_onnx)))
results["onnx_align"] = {"max_abs_diff": diff, "n": len(X),
                         "pass": bool(diff < 1e-4),
                         "note": "部署 ONNX 与重训同配置 LGBMRegressor(400/31,seed=42) 全量对比"}
print(f"[1] onnx align max|d| = {diff:.2e}", flush=True)

# ---------- 2. RidgeCV alpha 5 折稳定性 ----------
F = pd.read_csv(ROOT / "experiments" / "exp010_m1_unify" / "features_384tta.csv", index_col=0)
dfp = pd.read_csv(ROOT / "data" / "petfinder-pawpularity-score" / "train.csv")
assert list(dfp["Id"]) == list(F.index)
yp = dfp["Pawpularity"].values.astype(float)
gpaw = pd.read_csv(ROOT / "experiments" / "exp008_pawpularity_leakage" / "groups.csv")
gmap = dfp["Id"].map(dict(zip(gpaw["Id"], gpaw["group"]))).values

alphas_grid = [1e2, 1e3, 3e3, 1e4, 3e4, 1e5]
fold_alphas = []
for tr, _ in GroupKFold(n_splits=5).split(F.values, yp, groups=gmap):
    rc = RidgeCV(alphas=alphas_grid).fit(F.values[tr], yp[tr])
    fold_alphas.append(float(rc.alpha_))
results["ridge_alpha_folds"] = {"per_fold": fold_alphas, "consistent": len(set(fold_alphas)) == 1,
                                "deploy_alpha": json.loads((APP / "m2_ridge_head.json").read_text())["alpha"]}
print(f"[2] ridge alphas per fold = {fold_alphas}", flush=True)

# ---------- 3. P@100 seed 稳健性 ----------
urgent = (y >= 3).astype(int)
groups = df["RescuerID"].values

def p100_oof(n_est, leaves, seed):
    o = np.zeros(len(y))
    for f, (tr, va) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=groups)):
        mm = lgb.LGBMRegressor(n_estimators=n_est, learning_rate=0.05, num_leaves=leaves,
                               feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                               min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                               random_state=seed * 10 + f, verbose=-1)
        mm.fit(X.iloc[tr], y[tr])
        o[va] = mm.predict(X.iloc[va], num_iteration=mm.best_iteration_)
    idx = np.argsort(-o)[:100]
    return float(urgent[idx].mean()), float(roc_auc_score(urgent, o)), float(spearmanr(o, y).statistic)

for tag, (ne, nl) in {"reg_400_31": (400, 31), "reg_600_63": (600, 63)}.items():
    rows = []
    for s in (1, 2, 3):
        t0 = time.time()
        p100, auc, sp = p100_oof(ne, nl, s)
        rows.append({"seed": s, "p_at_100": round(p100, 2), "auc": round(auc, 4),
                     "spearman": round(sp, 4), "sec": round(time.time() - t0)})
        print(f"[3] {tag} seed{s}: {rows[-1]}", flush=True)
    results[tag] = {"runs": rows,
                    "p100_mean": round(float(np.mean([r["p_at_100"] for r in rows])), 2),
                    "auc_mean": round(float(np.mean([r["auc"] for r in rows])), 4),
                    "spearman_mean": round(float(np.mean([r["spearman"] for r in rows])), 4)}

results["conclusion_seed_robustness"] = {
    "p100_400_31_ge_600_63_all_seeds": bool(all(
        a["p_at_100"] >= b["p_at_100"] for a, b in zip(results["reg_400_31"]["runs"], results["reg_600_63"]["runs"]))),
}

(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(results, ensure_ascii=False, indent=2))
