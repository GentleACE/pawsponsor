# -*- coding: utf-8 -*-
"""实验 exp004：排序打分方式比较（triage 的产品形态是排序，不是分类）。

协议（预注册）:
  - 特征: exp003 配置B（enhanced，缓存复用）
  - 划分: GroupKFold(5) by RescuerID（与 exp003 相同）
  - 三种打分:
      mc   : 多分类 → E[speed] = Σ_k p_k · k
      reg  : LGBMRegressor 直接回归速度
      bin  : 二分类"长等待"(speed>=3) → P(longwait)
  - OOF 指标: AUC(对长等待标签)、Spearman(score, speed)、P@50/P@100/P@500
    （P@K = 排序后前 K 名中真实长等待宠物占比——产品主指标：
     首屏 top-K 展示的"命中急待救助宠物"的比例）
  - 预注册选择规则: 主指标 P@100 最高者胜；并列时 AUC 高者胜
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import load_train  # noqa: E402

OUT = ROOT / "experiments" / "exp004_ranking_scoring"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
CACHE = ROOT / "experiments" / "exp006_feature_ablation" / "features_cache_best.csv"

NOTE_PROTOCOL = """# exp004 · 排序打分方式比较

## 协议（预注册，先于结果固定）

- 特征：exp006 消融胜者 base+meta_nolum（20 特征）。协议偏差记录：原预注册为 exp003
  配置B（30 特征，GroupKFold kappa 0.2672），经 exp006 预注册消融规则改选为
  base+meta_nolum（0.2628，20 特征）——差距 0.0044 在规则容忍内，换取更小 ONNX 特征集；
  消融表中 kappa 最高的 base+meta（0.2712）按同规则让位于更简配置，两数字均如实报告
- 划分：GroupKFold(5) by RescuerID
- 三种打分：mc=E[speed]（多分类期望）、reg=回归速度、bin=P(长等待, speed≥3)
- 指标：AUC / Spearman / P@50 / P@100 / P@500
- 选择规则（预注册）：主指标 P@100 最高者胜，并列以 AUC 决胜
- 产品含义：首屏 top-K 展示 = 捐赠人最先看到的宠物，P@100 直接对应"急待救助宠物
  出现在首位展示区的概率"
"""


def topk_precision(score: np.ndarray, urgent: np.ndarray, k: int) -> float:
    idx = np.argsort(-score)[:k]
    return float(urgent[idx].mean())


def main():
    df = load_train()
    y = df["AdoptionSpeed"].values.astype(int)
    y_bin = (y >= 3).astype(int)
    groups = df["RescuerID"].values
    X = pd.read_csv(CACHE, index_col=0)
    print(f"features: {X.shape}, longwait rate: {y_bin.mean():.3f}")

    gkf = GroupKFold(n_splits=5)
    oof_espeed = np.zeros(len(y))
    oof_reg = np.zeros(len(y))
    oof_bin = np.zeros(len(y))
    oof_mc_pred = np.zeros(len(y), dtype=int)

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        mc = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=600,
                                learning_rate=0.05, num_leaves=63, feature_fraction=0.9,
                                bagging_fraction=0.9, bagging_freq=1, min_child_samples=30,
                                reg_alpha=0.1, reg_lambda=0.1, random_state=SEED + fold, verbose=-1)
        mc.fit(X.iloc[tr], y[tr])
        p = mc.predict_proba(X.iloc[va], num_iteration=mc.best_iteration_)
        oof_espeed[va] = p @ np.arange(5)
        oof_mc_pred[va] = p.argmax(1)

        rg = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                               feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                               min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                               random_state=SEED + fold, verbose=-1)
        rg.fit(X.iloc[tr], y[tr])
        oof_reg[va] = rg.predict(X.iloc[va], num_iteration=rg.best_iteration_)

        bn = lgb.LGBMClassifier(objective="binary", n_estimators=600, learning_rate=0.05,
                                num_leaves=63, feature_fraction=0.9, bagging_fraction=0.9,
                                bagging_freq=1, min_child_samples=30, reg_alpha=0.1,
                                reg_lambda=0.1, random_state=SEED + fold, verbose=-1)
        bn.fit(X.iloc[tr], y_bin[tr])
        oof_bin[va] = bn.predict_proba(X.iloc[va], num_iteration=bn.best_iteration_)[:, 1]
        print(f"fold {fold} done")

    methods = {}
    for name, score in [("mc_espeed", oof_espeed), ("reg_speed", oof_reg), ("bin_prob", oof_bin)]:
        methods[name] = {
            "auc": round(float(roc_auc_score(y_bin, score)), 4),
            "spearman": round(float(spearmanr(score, y).statistic), 4),
            "p_at_50": round(topk_precision(score, y_bin, 50), 4),
            "p_at_100": round(topk_precision(score, y_bin, 100), 4),
            "p_at_500": round(topk_precision(score, y_bin, 500), 4),
        }
    methods["mc_kappa_for_continuity"] = round(
        float(__import__("sklearn.metrics", fromlist=["cohen_kappa_score"])
              .cohen_kappa_score(y, oof_mc_pred, weights="quadratic")), 4)
    methods["base_urgent_rate"] = round(float(y_bin.mean()), 4)

    best = max(methods.keys() & {"mc_espeed", "reg_speed", "bin_prob"},
               key=lambda k: (methods[k]["p_at_100"], methods[k]["auc"]))
    results = {"seed": SEED, "protocol": "GroupKFold(5) by RescuerID",
               "n": len(y), "best_scoring": best, "methods": methods}

    np.savez(OUT / "oof_arrays.npz", oof_espeed=oof_espeed, oof_reg=oof_reg,
             oof_bin=oof_bin, oof_mc_pred=oof_mc_pred, y=y, y_bin=y_bin)

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    note = NOTE_PROTOCOL + f"""
## 结果（脚本自动填入）

| 打分 | AUC | Spearman | P@50 | P@100 | P@500 |
|---|---|---|---|---|---|
| mc E[speed] | {methods['mc_espeed']['auc']} | {methods['mc_espeed']['spearman']} | {methods['mc_espeed']['p_at_50']} | {methods['mc_espeed']['p_at_100']} | {methods['mc_espeed']['p_at_500']} |
| reg speed | {methods['reg_speed']['auc']} | {methods['reg_speed']['spearman']} | {methods['reg_speed']['p_at_50']} | {methods['reg_speed']['p_at_100']} | {methods['reg_speed']['p_at_500']} |
| bin P(longwait) | {methods['bin_prob']['auc']} | {methods['bin_prob']['spearman']} | {methods['bin_prob']['p_at_50']} | {methods['bin_prob']['p_at_100']} | {methods['bin_prob']['p_at_500']} |

- 基准：全体长等待率 {methods['base_urgent_rate']}（P@K 的随机水平）
- 胜者（预注册规则）：**{best}**
- 多分类 OOF kappa（连续性参照 exp003）：{methods['mc_kappa_for_continuity']}
"""
    (OUT / "note.md").write_text(note, encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
