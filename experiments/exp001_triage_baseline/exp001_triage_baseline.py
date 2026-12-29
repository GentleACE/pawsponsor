# -*- coding: utf-8 -*-
"""实验 exp001：紧迫度 triage 基线（LightGBM 多分类 → AdoptionSpeed）。

协议（预注册）:
  - 数据: PetFinder Adoption Prediction train.csv（14,993 条）
  - 特征: 纯表格（物种/年龄/品种 top-N/健康/照片数/描述长度/名称存在性），不含图片与文本向量
  - 划分: StratifiedKFold 5 折, seed=42
  - 模型: LGBMClassifier objective=multiclass
  - 指标: OOF quadratic weighted kappa（原赛指标）+ macro F1 + accuracy
  - 产出: 混淆矩阵、特征重要性 top20、results json、note
"""
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "experiments" / "exp001_triage_baseline"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

NOTE_PROTOCOL = """# exp001 · 紧迫度 triage 基线

## 协议（预注册，先于结果固定）

- 假设：纯表格特征即可为筹款优先级排序提供有效信号（基线门槛）
- 特征：Type / Age(log) / Breed1(top30+other) / Gender / MaturitySize / FurLength /
  Vaccinated / Dewormed / Sterilized / Health / Quantity / Fee(log+has_fee) /
  State(top15+other) / PhotoAmt / desc_len / name_exists
- 划分：StratifiedKFold(k=5, seed=42)，全量 14,993 条训练
- 模型：LightGBM 多分类 (objective=multiclass, num_class=5)
- 主指标：OOF 二次加权 kappa（原赛官方指标）；辅指标 macro-F1、accuracy
- 通过标准：kappa 显著高于多数类基线（accuracy 之最高类占比）
- 限制：不含图片与文本语义特征（W2–W3 增强）；标签 0–4 为序数，多分类未利用序数结构
"""

def load():
    for cand in DATA.rglob("train.csv"):
        if "adoption" in str(cand).lower():
            return pd.read_csv(cand)
    for cand in DATA.rglob("train.csv"):
        return pd.read_csv(cand)
    raise FileNotFoundError("train.csv not found")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["type"] = (df["Type"] == 1).astype(int)  # 1=dog
    out["age_log"] = np.log1p(df["Age"])
    top_breeds = df["Breed1"].value_counts().head(30).index
    out["breed1"] = df["Breed1"].where(df["Breed1"].isin(top_breeds), -1)
    out["gender"] = df["Gender"]
    out["maturity"] = df["MaturitySize"]
    out["furlen"] = df["FurLength"]
    out["vaccinated"] = df["Vaccinated"]
    out["dewormed"] = df["Dewormed"]
    out["sterilized"] = df["Sterilized"]
    out["health"] = df["Health"]
    out["quantity"] = df["Quantity"].clip(upper=6)
    out["fee_log"] = np.log1p(df["Fee"])
    out["has_fee"] = (df["Fee"] > 0).astype(int)
    top_states = df["State"].value_counts().head(15).index
    out["state"] = df["State"].where(df["State"].isin(top_states), -1)
    out["photoamt"] = df["PhotoAmt"].clip(upper=10)
    out["videoamt"] = df["VideoAmt"].clip(upper=5)
    out["desc_len"] = df["Description"].fillna("").astype(str).str.len().clip(upper=2000)
    out["name_exists"] = (df["Name"].notna() & (df["Name"].astype(str).str.strip() != "")).astype(int)
    return out


def main():
    df = load()
    X = build_features(df)
    y = df["AdoptionSpeed"].values
    results = {"n": len(df), "seed": SEED, "features": list(X.columns)}

    maj = pd.Series(y).value_counts(normalize=True).iloc[0]
    results["majority_class_acc"] = round(float(maj), 4)

    oof_pred = np.zeros(len(df), dtype=int)
    importances = np.zeros(X.shape[1])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        model = lgb.LGBMClassifier(
            objective="multiclass", num_class=5, n_estimators=600, learning_rate=0.05,
            num_leaves=63, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
            min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1, random_state=SEED + fold,
            verbose=-1,
        )
        model.fit(X.iloc[tr], y[tr])
        p = model.predict(X.iloc[va], num_iteration=model.best_iteration_)
        oof_pred[va] = p
        importances += model.feature_importances_ / 5
        print(f"fold {fold} done")

    kappa = cohen_kappa_score(y, oof_pred, weights="quadratic")
    macro_f1 = f1_score(y, oof_pred, average="macro")
    acc = accuracy_score(y, oof_pred)
    results.update({"oof_kappa_qw": round(float(kappa), 4), "oof_macro_f1": round(float(macro_f1), 4),
                    "oof_acc": round(float(acc), 4)})

    cm = confusion_matrix(y, oof_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    ax.set_title(f"混淆矩阵 · OOF kappa(QW)={kappa:.3f} macroF1={macro_f1:.3f}")
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=130)
    plt.close()

    imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(20)
    results["top_importance"] = {k: int(v) for k, v in imp.items()}
    imp.sort_values().plot.barh(figsize=(7, 6), color="#4C78A8")
    plt.title("特征重要性 top20 (split counts)")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=130)
    plt.close()

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    note = NOTE_PROTOCOL + f"""
## 结果（脚本自动填入）

- OOF quadratic weighted kappa: **{kappa:.4f}**
- OOF macro-F1 / accuracy: {macro_f1:.4f} / {acc:.4f}（多数类基线 acc={maj:.3f}）
- Top 特征: {", ".join(imp.head(8).index.tolist())}
- 结论与下一步: 见 W2–W3 增强计划（情感特征、序数建模、图片特征）
"""
    (OUT / "note.md").write_text(note, encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
