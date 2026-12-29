# -*- coding: utf-8 -*-
"""W1 EDA：Adoption Prediction + Pawpularity 双数据集探索。

输出:
  reports/figures/*.png          图表
  reports/eda_stats.json         全部关键统计
运行: python src/eda_w1.py
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

stats = {}


def find_dir(*parts):
    """在 data 下容错查找目录（解压结构可能有大小写变体）。"""
    for cand in ROOT.rglob("/".join(parts)):
        if cand.is_dir():
            return cand
    for cand in DATA.rglob("/".join(parts)):
        if cand.is_dir():
            return cand
    return None


def find_file(name_sub):
    hits = [p for p in DATA.rglob(name_sub) if p.is_file()]
    return hits[0] if hits else None


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------- #
# 1. Adoption Prediction
# ---------------------------------------------------------------- #
def eda_adoption():
    hits = [p for p in DATA.rglob("train.csv") if "adoption" in str(p).lower()]
    train_csv = hits[0] if hits else None
    if train_csv is None:
        print("!! adoption train.csv 未找到")
        return
    # 官方结构: petfinder-adoption-prediction/train/train.csv
    df = pd.read_csv(train_csv)
    print(f"adoption train: {df.shape}, from {train_csv}")
    stats["adoption"] = {"shape": list(df.shape)}

    asdf = df["AdoptionSpeed"].value_counts().sort_index()
    stats["adoption"]["adoption_speed_counts"] = {int(k): int(v) for k, v in asdf.items()}
    stats["adoption"]["adoption_speed_pct"] = {int(k): round(v / len(df) * 100, 1) for k, v in asdf.items()}

    # 缺失与文本
    stats["adoption"]["name_missing_pct"] = round((df["Name"].isna() | (df["Name"].astype(str).str.strip() == "")).mean() * 100, 1)
    stats["adoption"]["desc_missing"] = int(df["Description"].isna().sum())
    stats["adoption"]["desc_len"] = df["Description"].fillna("").astype(str).str.len().describe()[["mean", "50%", "max"]].round(0).to_dict()
    stats["adoption"]["n_rescuers"] = int(df["RescuerID"].nunique())
    stats["adoption"]["type_pct"] = df["Type"].map({1: "Dog", 2: "Cat"}).value_counts(normalize=True).round(3).to_dict()
    stats["adoption"]["age_months_mean"] = round(float(df["Age"].mean()), 1)
    stats["adoption"]["quantity_pct"] = df["Quantity"].value_counts(normalize=True).head(5).round(3).to_dict()
    stats["adoption"]["fee_zero_pct"] = round(float((df["Fee"] == 0).mean() * 100), 1)
    stats["adoption"]["photoamt_mean"] = round(float(df["PhotoAmt"].mean()), 2)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    asdf.plot.bar(ax=axes[0, 0], color="#4C78A8")
    axes[0, 0].set_title("AdoptionSpeed 分布 (0=当天被领养 … 4=未领养)")
    axes[0, 0].set_xlabel("")
    df["Age"].clip(upper=120).plot.hist(bins=40, ax=axes[0, 1], color="#72B7B2")
    axes[0, 1].set_title("年龄（月）分布，截断于120")
    df.groupby("Type")["AdoptionSpeed"].mean().plot.bar(ax=axes[0, 2], color="#F58518")
    axes[0, 2].set_title("平均 AdoptionSpeed 按物种 (1=狗 2=猫)")
    axes[0, 2].set_xlabel("")
    df.groupby("PhotoAmt")["AdoptionSpeed"].mean().head(12).plot(ax=axes[1, 0], marker="o", color="#E45756")
    axes[1, 0].set_title("平均 AdoptionSpeed 按照片数（越低越好）")
    df["Description"].fillna("").astype(str).str.len().clip(upper=2000).plot.hist(bins=40, ax=axes[1, 1], color="#54A24B")
    axes[1, 1].set_title("描述长度分布")
    df.boxplot(column="Age", by="AdoptionSpeed", ax=axes[1, 2])
    axes[1, 2].set_title("年龄 vs AdoptionSpeed")
    axes[1, 2].figure.suptitle("")
    savefig("adoption_overview.png")

    # 健康类字段与标签交叉
    health_cols = ["Vaccinated", "Dewormed", "Sterilized", "Health"]
    cross = {c: df.groupby(c)["AdoptionSpeed"].mean().round(2).to_dict() for c in health_cols}
    stats["adoption"]["health_vs_speed_mean"] = cross

    # 情感与元数据 JSON 覆盖率抽样
    sent_dir = find_dir("train_sentiment")
    if sent_dir is not None:
        petids = set(df["PetID"])
        n_json = len(list(sent_dir.glob("*.json")))
        stats["adoption"]["sentiment_json_count"] = n_json
        stats["adoption"]["sentiment_coverage_pct"] = round(n_json / len(df) * 100, 1)
        sample = sorted(sent_dir.glob("*.json"))[:3]
        import json as _j
        ok = []
        for f in sample:
            try:
                d = _j.loads(f.read_text(encoding="utf-8"))
                doc = d.get("documentSentiment", {})
                ok.append({"pet": f.stem, "score": doc.get("score"), "magnitude": doc.get("magnitude")})
            except Exception:
                pass
        stats["adoption"]["sentiment_samples"] = ok

    meta_dir = find_dir("train_metadata")
    if meta_dir is not None:
        stats["adoption"]["metadata_json_count"] = len(list(meta_dir.glob("*.json")))

    img_dir = find_dir("train_images")
    if img_dir is not None:
        imgs = list(img_dir.glob("*.jpg"))
        stats["adoption"]["train_image_count"] = len(imgs)
        stats["adoption"]["pets_with_photo_pct"] = round(len({p.stem.split("-")[0] for p in imgs}) / len(df) * 100, 1)


# ---------------------------------------------------------------- #
# 2. Pawpularity
# ---------------------------------------------------------------- #
def eda_pawpularity():
    csv = None
    for cand in DATA.rglob("*.csv"):
        if "pawpularity" in str(cand).lower() and "train" in str(cand).lower():
            csv = cand
            break
    if csv is None:
        print("!! pawpularity train.csv 未找到")
        return
    df = pd.read_csv(csv)
    print(f"pawpularity train: {df.shape}, from {csv}")
    flags = [c for c in df.columns if c not in ("Id", "Pawpularity")]
    stats["pawpularity"] = {"shape": list(df.shape), "flags": flags}

    stats["pawpularity"]["score_mean"] = round(float(df["Pawpularity"].mean()), 1)
    stats["pawpularity"]["score_std"] = round(float(df["Pawpularity"].std()), 1)
    stats["pawpularity"]["score_minmax"] = [int(df["Pawpularity"].min()), int(df["Pawpularity"].max())]

    # flag 流行度与分数关系
    preval = {c: round(float(df[c].mean()), 3) for c in flags}
    stats["pawpularity"]["flag_prevalence"] = preval
    delta = {c: round(float(df.loc[df[c] == 1, "Pawpularity"].mean() - df.loc[df[c] == 0, "Pawpularity"].mean()), 2) for c in flags}
    stats["pawpularity"]["score_delta_flag1_vs_0"] = delta
    corr = {c: round(float(df[c].corr(df["Pawpularity"])), 3) for c in flags}
    stats["pawpularity"]["flag_score_corr"] = corr

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    df["Pawpularity"].plot.hist(bins=40, ax=axes[0], color="#4C78A8")
    axes[0].set_title("Pawpularity 分数分布")
    pd.Series(delta).sort_values().plot.barh(ax=axes[1], color="#E45756")
    axes[1].set_title("flag=1 相对 flag=0 的分数差")
    pd.Series(corr).sort_values().plot.barh(ax=axes[2], color="#72B7B2")
    axes[2].set_title("flag 与分数的相关系数")
    savefig("pawpularity_overview.png")

    # flag 间相关热图
    cm = df[flags].corr().values
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(flags)))
    ax.set_xticklabels(flags, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(flags)))
    ax.set_yticklabels(flags, fontsize=9)
    for i in range(len(flags)):
        for j in range(len(flags)):
            ax.text(j, i, f"{cm[i, j]:.1f}"[1:], ha="center", va="center", fontsize=7,
                    color="white" if abs(cm[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("12 个构图 flag 相关系数矩阵")
    savefig("pawpularity_flag_corr.png")

    # 图片抽检
    img_dir = csv.parent / "train"
    if not img_dir.exists():
        for cand in DATA.rglob("train"):
            if (cand / (df["Id"].iloc[0] + ".jpg")).exists():
                img_dir = cand
                break
    if img_dir.exists():
        import cv2
        sizes = []
        for p in sorted(img_dir.glob("*.jpg"))[:100]:
            im = cv2.imread(str(p))
            if im is not None:
                sizes.append(im.shape[:2])
        if sizes:
            h = [s[0] for s in sizes]
            w = [s[1] for s in sizes]
            stats["pawpularity"]["image_hw_sample100"] = {"h_mean": round(float(np.mean(h)), 1), "w_mean": round(float(np.mean(w)), 1),
                                                          "h_min": int(min(h)), "h_max": int(max(h))}
        stats["pawpularity"]["image_dir"] = str(img_dir)


def main():
    if not DATA.exists():
        print("!! data/ 不存在")
        sys.exit(1)
    eda_adoption()
    eda_pawpularity()
    out = ROOT / "reports" / "eda_stats.json"
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {out}")


if __name__ == "__main__":
    main()
