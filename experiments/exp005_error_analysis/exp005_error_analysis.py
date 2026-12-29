# -*- coding: utf-8 -*-
"""实验 exp005：误差分析与校准（writeup 的 honest error analysis 素材来源）。

协议（预注册）:
  - 输入: exp004 的 OOF 数组（三打分 + 多分类预测 + 真值），不重新训练
  - 分析1: 校准——bin P(longwait) 的可靠性曲线（校准差的概率不可直接展示给用户）
  - 分析2: 排序质量曲线——P@K (K=10..500) 三打分对比
  - 分析3: 亚组误差——按物种/年龄段/健康/照片数分组报告 P@100 与 Spearman
  - 分析4: Top100 失手画像——排进 top100 但非长等待的宠物长什么样
  - 产出: 2 图 + stats json + note（含可直接引用的结论句）
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import load_train  # noqa: E402

EXP4 = ROOT / "experiments" / "exp004_ranking_scoring"
OUT = ROOT / "experiments" / "exp005_error_analysis"
OUT.mkdir(parents=True, exist_ok=True)


def topk_precision(score, urgent, k):
    idx = np.argsort(-score)[:k]
    return float(urgent[idx].mean())


def main():
    df = load_train()
    z = np.load(EXP4 / "oof_arrays.npz")
    oof_espeed, oof_reg, oof_bin = z["oof_espeed"], z["oof_reg"], z["oof_bin"]
    oof_mc_pred, y, y_bin = z["oof_mc_pred"], z["y"], z["y_bin"]
    results = {"n": len(y)}

    # ---- 分析1: 校准（bin_prob）----
    prob_true, prob_pred = calibration_curve(y_bin, oof_bin, n_bins=10, strategy="quantile")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(prob_pred, prob_true, marker="o", color="#4C78A8", label="bin P(longwait)")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#9d9d9d", lw=1)
    axes[0].set_xlabel("预测概率（分位分箱）")
    axes[0].set_ylabel("真实长等待比例")
    axes[0].set_title("校准曲线（对角线=完美校准）")
    axes[0].legend()

    # ---- 分析2: P@K 曲线 ----
    ks = [10, 25, 50, 100, 200, 300, 500]
    curves = {name: [topk_precision(s, y_bin, k) for k in ks]
              for name, s in [("mc E[speed]", oof_espeed), ("reg speed", oof_reg), ("bin prob", oof_bin)]}
    for name, vals in curves.items():
        axes[1].plot(ks, vals, marker="o", label=name)
    axes[1].axhline(y_bin.mean(), ls="--", color="#9d9d9d", lw=1, label=f"随机水平 {y_bin.mean():.2f}")
    axes[1].set_xlabel("K（首屏展示数）")
    axes[1].set_ylabel("P@K")
    axes[1].set_title("排序质量曲线")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUT / "calibration_and_patk.png", dpi=130)
    plt.close()
    results["patk_curves"] = {k2: dict(zip(map(str, ks), v)) for k2, v in curves.items()}

    # ---- 分析3: 亚组误差（用 P@100 与 Spearman）----
    subgroups = {}
    sub_def = {
        "type": df["Type"].map({1: "Dog", 2: "Cat"}).values,
        "age_group": pd.cut(df["Age"], bins=[-1, 6, 24, 999], labels=["幼年(≤6月)", "成年(7-24月)", "高龄(>24月)"]).astype(str).values,
        "health": df["Health"].map({1: "健康", 2: "轻伤", 3: "重伤"}).values,
        "photoamt": pd.cut(df["PhotoAmt"], bins=[-1, 1, 4, 999], labels=["0-1张", "2-4张", "≥5张"]).astype(str).values,
    }
    for gname, gvals in sub_def.items():
        rows = {}
        for g in sorted(set(gvals)):
            m = gvals == g
            if m.sum() < 50:
                continue
            rows[str(g)] = {
                "n": int(m.sum()),
                "p_at_100": round(topk_precision(oof_espeed[m], y_bin[m], min(100, int(m.sum()))), 4),
                "spearman": round(float(spearmanr(oof_espeed[m], y[m]).statistic), 4),
            }
        subgroups[gname] = rows
    results["subgroups"] = subgroups

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, (gname, rows) in zip(axes, subgroups.items()):
        names = list(rows.keys())
        vals = [rows[k]["p_at_100"] for k in names]
        ax.bar(names, vals, color="#4C78A8")
        ax.set_title(f"P@100 by {gname}")
        ax.tick_params(axis="x", labelrotation=20)
    plt.tight_layout()
    plt.savefig(OUT / "subgroup_p100.png", dpi=130)
    plt.close()

    # ---- 分析4: Top100 失手画像（打分方式: mc E[speed]，与 exp004 胜者一致时才引用）----
    top100 = np.argsort(-oof_espeed)[:100]
    miss = top100[y_bin[top100] == 0]
    hit = top100[y_bin[top100] == 1]
    results["top100_profile"] = {
        "n_miss": int(len(miss)),
        "miss_mean_true_speed": round(float(y[miss].mean()), 2) if len(miss) else None,
        "miss_y_distribution": {str(int(v)): int((y[miss] == v).sum()) for v in np.unique(y[miss])} if len(miss) else {},
        "hit_mean_true_speed": round(float(y[hit].mean()), 2),
        "miss_age_mean": round(float(df["Age"].values[miss].mean()), 1) if len(miss) else None,
        "miss_photoamt_mean": round(float(df["PhotoAmt"].values[miss].mean()), 1) if len(miss) else None,
    }

    # ---- 混淆矩阵 3<->4 焦点 ----
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(y, oof_mc_pred):
        cm[t, p] += 1
    results["confusion"] = cm.tolist()
    results["conf_34_rate"] = round(float((cm[3, 4] + cm[4, 3]) / max(cm.sum(), 1) * 100), 2)

    (OUT / "stats.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    note = """# exp005 · 误差分析与校准

## 协议（预注册）

输入 exp004 OOF 数组，不重训。四项分析：校准 / P@K 曲线 / 亚组误差 / Top100 失手画像。
结果与可直接引用的结论句见 stats.json 与 W2 报告。
"""
    (OUT / "note.md").write_text(note, encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
