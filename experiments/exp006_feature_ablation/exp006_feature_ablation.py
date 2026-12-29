# -*- coding: utf-8 -*-
"""实验 exp006：特征族消融（GroupKFold 下哪些增强真正泛化）。

协议（预注册）:
  - 基座 + 特征族 {desc, sent, meta, meta_no_lum} 的 8 个组合
  - 划分/模型同 exp003（GroupKFold(5) by RescuerID, LGBM multiclass）
  - 指标: OOF kappa(QW)
  - 预注册选择规则: kappa 最高者胜；若与更简单配置差距 ≤ 0.01，取特征更少者
    （理由: ONNX 浏览器端部署偏好小特征集）
  - 质疑动机: exp003 中 meta_lum_mean 重要性异常高（24633），疑似学到
    "救助者拍摄习惯"而非宠物信号——本实验验证 meta 族的真实贡献
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import load_train  # noqa: E402

OUT = ROOT / "experiments" / "exp006_feature_ablation"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
CACHE = ROOT / "experiments" / "exp003_feature_enhancement" / "features_cache.csv"

BASE = ["type", "age_log", "breed1", "gender", "maturity", "furlen", "vaccinated",
        "dewormed", "sterilized", "health", "quantity", "fee_log", "has_fee", "state",
        "photoamt", "videoamt", "desc_len", "name_exists"]
DESC = ["desc_len_log", "has_desc"]
SENT = ["sent_score", "sent_magnitude", "sent_max_score", "sent_min_score",
        "sent_n_sents", "sent_score_std"]
META = ["meta_lum_mean", "meta_lum_std", "meta_label_div", "meta_n_files"]
META_NOLUM = ["meta_label_div", "meta_n_files"]

CONFIGS = {
    "base": BASE,
    "base+desc": BASE + DESC,
    "base+sent": BASE + SENT,
    "base+meta": BASE + META,
    "base+meta_nolum": BASE + META_NOLUM,
    "base+sent+desc": BASE + SENT + DESC,
    "base+sent+desc+meta_nolum": BASE + SENT + DESC + META_NOLUM,
    "full": BASE + DESC + SENT + META,
}


def run(X, y, groups):
    oof = np.zeros(len(y), dtype=int)
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        m = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=600,
                               learning_rate=0.05, num_leaves=63, feature_fraction=0.9,
                               bagging_fraction=0.9, bagging_freq=1, min_child_samples=30,
                               reg_alpha=0.1, reg_lambda=0.1, random_state=SEED + fold, verbose=-1)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_)
    return round(float(cohen_kappa_score(y, oof, weights="quadratic")), 4), \
        round(float(f1_score(y, oof, average="macro")), 4), \
        round(float(accuracy_score(y, oof)), 4)


def main():
    t0 = time.time()
    df = load_train()
    y = df["AdoptionSpeed"].values
    groups = df["RescuerID"].values
    Xall = pd.read_csv(CACHE, index_col=0)
    print(f"cached features: {Xall.shape}")

    results = {"protocol": "GroupKFold(5) by RescuerID", "seed": SEED, "configs": {}}
    for name, cols in CONFIGS.items():
        kappa, mf1, acc = run(Xall[cols], y, groups)
        results["configs"][name] = {"kappa_qw": kappa, "macro_f1": mf1, "acc": acc,
                                    "n_features": len(cols)}
        print(f"  {name:32s} kappa={kappa:.4f} ({len(cols)} feats)")

    best_kappa = max(v["kappa_qw"] for v in results["configs"].values())
    winners = [k for k, v in results["configs"].items()
               if v["kappa_qw"] >= best_kappa - 0.01]
    best = min(winners, key=lambda k: results["configs"][k]["n_features"])
    results["best"] = best
    results["best_cols"] = CONFIGS[best]

    Xall[CONFIGS[best]].to_csv(OUT / "features_cache_best.csv")
    results["features_cache_best"] = str(OUT / "features_cache_best.csv")

    names = list(results["configs"].keys())
    kappas = [results["configs"][k]["kappa_qw"] for k in names]
    plt.figure(figsize=(9, 5))
    plt.barh(names[::-1], kappas[::-1], color="#4C78A8")
    plt.xlabel("OOF kappa(QW) under GroupKFold")
    plt.title("特征族消融")
    plt.tight_layout()
    plt.savefig(OUT / "ablation.png", dpi=130)
    plt.close()

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    note = """# exp006 · 特征族消融

## 协议（预注册）

8 个特征组合 × GroupKFold(5)，LGBM 同 exp003。选择规则：kappa 最高，
与更简配置差距 ≤0.01 时取特征更少者（ONNX 部署偏好小特征集）。

## 结果（脚本自动填入）

""" + "\n".join(f"- {k}: kappa={v['kappa_qw']} ({v['n_features']} feats)"
                for k, v in results["configs"].items()) + f"""

- **胜者: {best}**（特征已缓存 features_cache_best.csv）
- 总耗时: {time.time()-t0:.0f}s
"""
    (OUT / "note.md").write_text(note, encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "configs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
