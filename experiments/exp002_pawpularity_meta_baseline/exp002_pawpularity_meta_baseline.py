# -*- coding: utf-8 -*-
"""实验 exp002：Pawpularity 元数据基线（12 flag → 分数回归）。

协议（预注册）:
  - 数据: Pawpularity train.csv（9,912 行），特征仅 12 个构图 flag
  - 划分: KFold 5 折, seed=42
  - 模型: Ridge(α 扫描) 与 LightGBM 回归各一
  - 指标: OOF RMSE（原赛指标）+ MAE
  - 目的: 建立"图片 CNN 必须打败的 sensible baseline"（原赛经验值 RMSE≈21）
  - 产出: 预测散点、flag 重要性、results json、note
"""
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "experiments" / "exp002_pawpularity_meta_baseline"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

NOTE_PROTOCOL = """# exp002 · Pawpularity 元数据基线

## 协议（预注册，先于结果固定）

- 假设：12 个构图 flag 已携带可观分数信号，纯元数据即可建立有竞争力的基线
- 特征：Subject Focus / Eyes / Face / Near / Action / Accessory / Group / Collage / Human / Occlusion / Info / Blur
- 划分：KFold(k=5, seed=42)，全量 9,912 行
- 模型：RidgeCV + LightGBM 回归，取 OOF RMSE 较优者报告
- 主指标：OOF RMSE（原赛官方指标）；辅指标 MAE
- 通过标准：RMSE ≤ 22（接近原赛元数据经验水平）；CNN 目标（W4）= 显著低于此基线
- 限制：不含像素信息；分数为页面浏览量派生，用作筹款排序信号存在域偏移（writeup 中披露）
"""


def load():
    for cand in DATA.rglob("train.csv"):
        if "pawpularity" in str(cand).lower():
            return pd.read_csv(cand)
    raise FileNotFoundError("pawpularity train.csv not found")


def main():
    df = load()
    flags = [c for c in df.columns if c not in ("Id", "Pawpularity")]
    X = df[flags].astype(float)
    y = df["Pawpularity"].astype(float).values
    results = {"n": len(df), "seed": SEED, "flags": flags}

    oof_ridge = np.zeros(len(df))
    oof_lgb = np.zeros(len(df))
    imp = np.zeros(len(flags))
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(kf.split(X)):
        ridge = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0])
        ridge.fit(X.iloc[tr], y[tr])
        oof_ridge[va] = ridge.predict(X.iloc[va])
        m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31,
                              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                              min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                              random_state=SEED + fold, verbose=-1)
        m.fit(X.iloc[tr], y[tr])
        oof_lgb[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_)
        imp += m.feature_importances_ / 5
        print(f"fold {fold} done")

    def metrics(p):
        return {"rmse": round(float(np.sqrt(mean_squared_error(y, p))), 3),
                "mae": round(float(mean_absolute_error(y, p)), 3)}

    res_ridge, res_lgb = metrics(oof_ridge), metrics(oof_lgb)
    best_name, best_oof = ("lgb", oof_lgb) if res_lgb["rmse"] <= res_ridge["rmse"] else ("ridge", oof_ridge)
    results.update({"ridge": res_ridge, "lgb": res_lgb, "best": best_name,
                    "naive_mean_rmse": round(float(np.sqrt(mean_squared_error(y, np.full(len(y), y.mean())))), 3)})

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, best_oof, s=6, alpha=0.25, color="#4C78A8")
    lims = [0, 100]
    ax.plot(lims, lims, color="#E45756", lw=1)
    ax.set_xlabel("真实 Pawpularity"); ax.set_ylabel("OOF 预测")
    ax.set_title(f"{best_name} · OOF RMSE={results[best_name]['rmse']}（红线=完美预测）")
    plt.tight_layout()
    plt.savefig(OUT / "pred_scatter.png", dpi=130)
    plt.close()

    imp_s = pd.Series(imp, index=flags).sort_values(ascending=False)
    results["top_importance"] = {k: int(v) for k, v in imp_s.head(12).items()}
    imp_s.sort_values().plot.barh(figsize=(7, 5), color="#72B7B2")
    plt.title("flag 重要性 (split counts, LightGBM)")
    plt.tight_layout()
    plt.savefig(OUT / "flag_importance.png", dpi=130)
    plt.close()

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    note = NOTE_PROTOCOL + f"""
## 结果（脚本自动填入）

- OOF RMSE: ridge={res_ridge['rmse']} / lgb={res_lgb['rmse']}（最优 {best_name}）
- OOF MAE: ridge={res_ridge['mae']} / lgb={res_lgb['mae']}
- 均值预测朴素基线 RMSE: {results['naive_mean_rmse']}
- 结论: {best_name} 被选为 W4 CNN 的对照基线；CNN 通过标准 = OOF RMSE 显著低于 {results[best_name]['rmse']}
"""
    (OUT / "note.md").write_text(note, encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
