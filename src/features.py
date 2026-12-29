# -*- coding: utf-8 -*-
"""W2 共享特征工程：表格基座 + 情感 + 图片元数据聚合。

所有 triage 实验（exp003–005）统一引用，保证特征口径一致。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def load_train() -> pd.DataFrame:
    hits = [p for p in DATA.rglob("train.csv") if "adoption" in str(p).lower()]
    return pd.read_csv(hits[0])


def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """exp001 口径的纯表格特征（协议换 GroupKFold 后仍作对照配置）。"""
    out = pd.DataFrame(index=df.index)
    out["type"] = (df["Type"] == 1).astype(int)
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


_SENT_COLS = ["sent_score", "sent_magnitude", "sent_max_score", "sent_min_score",
              "sent_n_sents", "sent_score_std"]


def build_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Google Natural Language API 预提取的情感 JSON（官方 starter 附带，覆盖 96.3%）。"""
    sent_dir = next(d for d in DATA.rglob("train_sentiment") if d.is_dir())
    pet_index = {pid: i for i, pid in enumerate(df["PetID"])}
    rows = np.zeros((len(df), len(_SENT_COLS)))
    for f in sent_dir.glob("*.json"):
        i = pet_index.get(f.stem)
        if i is None:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        doc = d.get("documentSentiment", {})
        rows[i, 0] = float(doc.get("score") or 0.0)
        rows[i, 1] = float(doc.get("magnitude") or 0.0)
        scores = [s["sentiment"]["score"] for s in d.get("sentences", [])
                  if isinstance(s.get("sentiment"), dict) and s["sentiment"].get("score") is not None]
        if scores:
            arr = np.asarray(scores, dtype=float)
            rows[i, 2] = arr.max()
            rows[i, 3] = arr.min()
            rows[i, 4] = len(arr)
            rows[i, 5] = float(arr.std())
    return pd.DataFrame(rows, index=df.index, columns=_SENT_COLS)


_META_COLS = ["meta_lum_mean", "meta_lum_std", "meta_label_div", "meta_n_files"]
_PET_SUFFIX = re.compile(r"^(.*?)[-_]\d+$")


def build_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Google Cloud Vision metadata 聚合：主导色亮度均值/波动、标签多样性、文件数。"""
    meta_dir = next(d for d in DATA.rglob("train_metadata") if d.is_dir())
    pet_ids = set(df["PetID"])
    agg: dict[str, dict] = {}
    for f in meta_dir.glob("*.json"):
        stem = f.stem.replace(".jpg", "")
        m = _PET_SUFFIX.match(stem)
        pid = m.group(1) if m else stem
        if pid not in pet_ids:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        a = agg.setdefault(pid, {"lum": [], "labels": set(), "n": 0})
        a["n"] += 1
        colors = d.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
        if colors:
            c = colors[0].get("color", {})
            r, g, b = c.get("red", 0), c.get("green", 0), c.get("blue", 0)
            a["lum"].append((0.299 * r + 0.587 * g + 0.114 * b) / 255.0)
        for la in d.get("labelAnnotations", [])[:10]:
            if la.get("score", 0) >= 0.5:
                a["labels"].add(la.get("description", ""))
    rows = np.zeros((len(df), len(_META_COLS)))
    for i, pid in enumerate(df["PetID"]):
        a = agg.get(pid)
        if not a:
            continue
        rows[i, 2] = len(a["labels"])
        rows[i, 3] = a["n"]
        if a["lum"]:
            arr = np.asarray(a["lum"])
            rows[i, 0] = arr.mean()
            rows[i, 1] = arr.std()
    return pd.DataFrame(rows, index=df.index, columns=_META_COLS)


def build_enhanced_features(df: pd.DataFrame) -> pd.DataFrame:
    base = build_base_features(df)
    sent = build_sentiment_features(df)
    meta = build_meta_features(df)
    enh = base.copy()
    enh["desc_len_log"] = np.log1p(enh["desc_len"])
    enh["has_desc"] = (df["Description"].notna() & (df["Description"].fillna("").str.strip() != "")).astype(int)
    return pd.concat([enh, sent, meta], axis=1)
