# -*- coding: utf-8 -*-
"""实验 exp003：特征增强 + GroupKFold 协议修正。

协议（预注册）:
  - 划分: GroupKFold(k=5) 按 RescuerID 分组（修正 exp001 的随机分折泄漏：
    同一救助者的多只宠物不得同时出现在训练与验证集）
  - 配置A: exp001 基座特征（对照组）
  - 配置B: 基座 + 情感特征(sent_*) + 描述增强(has_desc/desc_len_log) + 图片元数据聚合(meta_*)
  - 模型: LGBMClassifier multiclass（参数同 exp001）
  - 主指标: OOF quadratic weighted kappa；辅指标 macro-F1 / accuracy
  - 通过标准: 配置B kappa ≥ 0.36（原赛纯表格参照 0.36–0.40）
  - 诚实性: 对照组 A 也用 GroupKFold 重新评估——A 的新数字才是可信基线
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
from features import build_base_features, build_enhanced_features, load_train  # noqa: E402

OUT = ROOT / "experiments" / "exp003_feature_enhancement"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

NOTE_PROTOCOL = """# exp003 · 特征增强 + GroupKFold 协议修正

## 协议（预注册，先于结果固定）

- 协议修正动机：RescuerID 泄漏——随机 StratifiedKFold 会把同一救助者的宠物同时放进训练/验证，
  而真实部署面对的是新救助者的新宠物。5,595 个救助者，随机分折 kappa 虚高。
- 划分：GroupKFold(k=5)，group=RescuerID
- 配置A（对照）：exp001 基座 18 特征
- 配置B（增强）：基座 + sent_score/magnitude/max/min/n_sents/std + has_desc + desc_len_log
  + meta_lum_mean/lum_std/label_div/n_files
- 模型：LightGBM multiclass（n=600, lr=0.05, leaves=63, 其余同 exp001）
- 主指标：OOF kappa(QW)；通过标准 B≥0.36
- 特征缓存：enhanced 特征落盘 features_cache.csv 供 exp004/005 复用
"""


def run_config(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, tag: str):
    oof_pred = np.zeros(len(y), dtype=int)
    imp = np.zeros(X.shape[1])
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        model = lgb.LGBMClassifier(
            objective="multiclass", num_class=5, n_estimators=600, learning_rate=0.05,
            num_leaves=63, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
            min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1, random_state=SEED + fold,
            verbose=-1,
        )
        model.fit(X.iloc[tr], y[tr])
        oof_pred[va] = model.predict(X.iloc[va], num_iteration=model.best_iteration_)
        imp += model.feature_importances_ / 5
        print(f"  [{tag}] fold {fold} done")
    return {
        "kappa_qw": round(float(cohen_kappa_score(y, oof_pred, weights="quadratic")), 4),
        "macro_f1": round(float(f1_score(y, oof_pred, average="macro")), 4),
        "acc": round(float(accuracy_score(y, oof_pred)), 4),
    }, imp


def main():
    t0 = time.time()
    df = load_train()
    y = df["AdoptionSpeed"].values
    groups = df["RescuerID"].values
    results = {"n": len(df), "n_rescuers": int(df["RescuerID"].nunique()),
               "seed": SEED, "protocol": "GroupKFold(5) by RescuerID"}

    X_base = build_base_features(df)
    print(f"base features: {X_base.shape}")

    cache = OUT / "features_cache.csv"
    if cache.exists():
        X_enh = pd.read_csv(cache, index_col=0)
        print(f"enhanced features loaded from cache: {X_enh.shape}")
    else:
        t1 = time.time()
        X_enh = build_enhanced_features(df)
        X_enh.to_csv(cache)
        print(f"enhanced features built in {time.time()-t1:.0f}s: {X_enh.shape} -> cache")

    res_a, imp_a = run_config(X_base, y, groups, "A-base")
    res_b, imp_b = run_config(X_enh, y, groups, "B-enhanced")
    results.update({"A_base": res_a, "B_enhanced": res_b})

    imp_s = pd.Series(imp_b, index=X_enh.columns).sort_values(ascending=False).head(20)
    results["top_importance_B"] = {k: int(v) for k, v in imp_s.items()}
    imp_s.sort_values().plot.barh(figsize=(7, 6), color="#4C78A8")
    plt.title("配置B 特征重要性 top20 (GroupKFold)")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=130)
    plt.close()

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    note = NOTE_PROTOCOL + f"""
## 结果（脚本自动填入）

- 配置A（基座，GroupKFold）: kappa(QW)={res_a['kappa_qw']} / macroF1={res_a['macro_f1']} / acc={res_a['acc']}
- 配置B（增强，GroupKFold）: kappa(QW)={res_b['kappa_qw']} / macroF1={res_b['macro_f1']} / acc={res_b['acc']}
- 增强收益 Δkappa: {res_b['kappa_qw'] - res_a['kappa_qw']:+.4f}
- 通过标准 B≥0.36: {'达标' if res_b['kappa_qw'] >= 0.36 else '未达标'}
- 总耗时: {time.time()-t0:.0f}s
"""
    (OUT / "note.md").write_text(note, encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
