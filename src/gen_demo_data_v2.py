"""demo_data v2 生成：100 只真实档案（12 列表 + 88 池）× 真实 adoption 原图。

对齐口径：features_cache.csv 按 train.csv 行序存储（exp010/013/014 验证），
m1 静态向量用行位置取（X24.iloc[df.index[petid_mask][0]]）。
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ADOPT = ROOT / "data" / "petfinder-adoption-prediction"
APP = ROOT / "app" / "mvp"

df = pd.read_csv(ADOPT / "train" / "train.csv")
X24 = pd.read_csv(ROOT / "experiments" / "exp003_feature_enhancement" / "features_cache.csv",
                  index_col=0)
BASE = ["type", "age_log", "breed1", "gender", "maturity", "furlen", "vaccinated", "dewormed",
        "sterilized", "health", "quantity", "fee_log", "has_fee", "state", "photoamt",
        "videoamt", "desc_len", "name_exists"]
SENT = ["sent_score", "sent_magnitude", "sent_max_score", "sent_min_score",
        "sent_n_sents", "sent_score_std"]
COLS = BASE + SENT
X24 = X24[COLS]
assert len(X24) == len(df) == 14993

rng = np.random.RandomState(11)
have_img = [pid for pid in df["PetID"].values
            if (ADOPT / "train_images" / f"{pid}-1.jpg").exists()]
print("pets with image-1:", len(have_img))

sel = rng.choice(have_img, 100, replace=False)
pos_of = {pid: i for i, pid in enumerate(df["PetID"].values)}  # 行位置映射

def row_by_pid(pid):
    return df.iloc[pos_of[pid]]

want = [4, 3, 4, 2, 3, 1, 2, 1, 2, 0, 1, 4]
picked = []
for s in want:
    cand = [p for p in sel if int(row_by_pid(p)["AdoptionSpeed"]) == s and p not in picked]
    picked.append(cand[0])
rest = [p for p in sel if p not in picked][:88]

def make_pet(i, pid):
    row = row_by_pid(pid)
    img_name = f"r_{pid}.jpg"
    shutil.copy(ADOPT / "train_images" / f"{pid}-1.jpg", APP / "img" / img_name)
    desc = str(row["Description"]) if pd.notna(row["Description"]) else ""
    return {
        "id": i + 1, "pet_id": pid,
        "name": str(row["Name"]) if pd.notna(row["Name"]) and str(row["Name"]).strip() else "Unnamed",
        "species": "Dog" if row["Type"] == 1 else "Cat",
        "age_mo": int(row["Age"]), "health": int(row["Health"]),
        "vaccinated": int(row["Vaccinated"]), "sterilized": int(row["Sterilized"]),
        "photoamt": int(min(row["PhotoAmt"], 10)), "img": f"img/{img_name}",
        "true_speed": int(row["AdoptionSpeed"]),
        "desc": desc[:2000],
        "m1": [round(float(v), 6) for v in X24.iloc[pos_of[pid]].values],
        "fee": 0 if row["Fee"] == 0 else int(row["Fee"]),
    }

pets = [make_pet(i, pid) for i, pid in enumerate(picked)]
pool = [make_pet(i, pid) for i, pid in enumerate(rest, start=len(picked))]
# 全库特征统计（Inspector 模式 z-score 基准）
mu = X24.mean(axis=0)
sd = X24.std(axis=0).replace(0, 1e-9)
stats = {"feat_order": COLS,
         "mean": [round(float(v), 6) for v in mu.values],
         "std": [round(float(v), 6) for v in sd.values]}
(APP / "demo_data.json").write_text(json.dumps(
    {"feature_order": COLS, "stats": stats, "pets": pets, "pool": pool},
    ensure_ascii=False), encoding="utf-8")

n_img = len(list((APP / "img").glob("r_*.jpg")))
for f in (APP / "img").glob("p*.jpg"):
    f.unlink()
print(f"pets={len(pets)} pool={len(pool)} imgs={n_img} "
      f"json_kb={round((APP / 'demo_data.json').stat().st_size / 1024)}")
