"""exp016: M2→M1 照片特征协同（特征层打通双引擎）

协议（先于结果固定）：
- 图片来源：adoption train 每宠第一张图（{PetID}-1.jpg；PhotoAmt=0 或缺图 -> 全零特征 + has_img=0）。
- 提取器：exp010/007c 同款 B0@384 + hflip TTA -> 1000 维 logits（GPU 提取一次，缓存）。
- 候选特征：
  a) photo_pred：M2 ridge 头打分（1 维，"照片吸引力"信号，与部署页面同公式）
  b) img_pca64：logits PCA(64)（**折内拟合**，GroupKFold 每折 fit on train，防泄漏）
  c) has_img（1 维）
- 对照：base+sent+svd64（exp015 胜者，5-seed 均值 P@100=0.890）。
- 增量配置：+photo_pred / +img_pca64 / +both（各 5-seed）。
- 决策规则：5-seed 均值 P@100 提升 > 0.015 才纳入。
- 注意：GroupKFold by RescuerID 已控制"拍摄习惯"泄漏（meta_lum 教训）——若照片特征
  在此口径下有效，则为宠物本身信号而非救助者信号。
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp016_photo_features"
OUT.mkdir(parents=True, exist_ok=True)
IMG_DIR = ROOT / "data" / "petfinder-adoption-prediction" / "train_images"
FCACHE = OUT / "img_logits.npy"

BASE = ["type", "age_log", "breed1", "gender", "maturity", "furlen", "vaccinated",
        "dewormed", "sterilized", "health", "quantity", "fee_log", "has_fee", "state",
        "photoamt", "videoamt", "desc_len", "name_exists"]
SENT = ["sent_score", "sent_magnitude", "sent_max_score", "sent_min_score",
        "sent_n_sents", "sent_score_std"]
COLS = BASE + SENT

df = pd.read_csv(ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv")
X = pd.read_csv(ROOT / "experiments" / "exp003_feature_enhancement" / "features_cache.csv",
                index_col=0)[COLS]
y = df["AdoptionSpeed"].values.astype(float)
urgent = (y >= 3).astype(int)
groups = df["RescuerID"].values
assert len(X) == len(df) == 14993

# ---------- 1. 图片 logits 提取（GPU，一次） ----------
if FCACHE.exists():
    L = np.load(FCACHE)
    print(f"img logits cache loaded {L.shape}")
else:
    import cv2
    import torch
    import torchvision
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    IMG = 384
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").to(device).eval()

    def imread_tensor(path):
        im = cv2.imread(str(path))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        im = (im - MEAN) / STD
        return torch.from_numpy(im.transpose(2, 0, 1))

    L = np.zeros((len(df), 1000), dtype=np.float32)
    batch, batch_ids = [], []

    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(device)
        with torch.no_grad():
            f = model(x)
            f2 = model(x.flip(-1))
        L[batch_ids] = ((f + f2) / 2).float().cpu().numpy()
        batch.clear(); batch_ids.clear()

    t0 = time.time()
    n_missing = 0
    for i, pid in enumerate(df["PetID"].values):
        p = IMG_DIR / f"{pid}-1.jpg"
        if p.exists():
            batch.append(imread_tensor(p)); batch_ids.append(i)
        else:
            n_missing += 1
        if len(batch) == 48:
            flush()
            if (i // 48) % 30 == 0:
                print(f"  imgs {i}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    flush()
    np.save(FCACHE, L)
    print(f"img logits done {L.shape} missing={n_missing} ({time.time()-t0:.0f}s)", flush=True)

has_img = (np.abs(L).sum(axis=1) > 0).astype(np.float32)
ridge = json.loads((ROOT / "app" / "mvp" / "m2_ridge_head.json").read_text())
photo_pred = L @ np.array(ridge["coef"], dtype=np.float32) + ridge["intercept"]
photo_pred = np.clip(photo_pred, 1, 100).astype(np.float32)

# ---------- 2. LGBM 消融（5 seeds，PCA 折内拟合） ----------
gkf = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

# 折内 PCA（划分固定，5 折 × 1 次）
fold_pca = []
t0 = time.time()
for tr, va in gkf:
    pca = PCA(n_components=64, random_state=0)
    Ptr = pca.fit_transform(L[tr]).astype(np.float32)
    Pva = pca.transform(L[va]).astype(np.float32)
    fold_pca.append((tr, va, Ptr, Pva))
print(f"fold pca done ({time.time()-t0:.0f}s) evr={pca.explained_variance_ratio_.sum():.3f}", flush=True)

# 折内文本 SVD（exp015 同款，复用协议）
texts = df["Description"].fillna("").astype(str).values
fold_text = []
from sklearn.feature_extraction.text import TfidfVectorizer
for tr, va in gkf:
    tfv = TfidfVectorizer(max_features=20000, stop_words="english", min_df=3, ngram_range=(1, 2))
    svd = TruncatedSVD(n_components=64, random_state=0)
    Ztr = svd.fit_transform(tfv.fit_transform(texts[tr])).astype(np.float32)
    Zva = svd.transform(tfv.transform(texts[va])).astype(np.float32)
    fold_text.append((tr, va, Ztr, Zva))
print("fold text svd done", flush=True)

def run(seed, cfg):
    o = np.zeros(len(y))
    fi = 0
    for (tr, va, Ztr, Zva), (tr2, va2, Ptr, Pva) in zip(fold_text, fold_pca):
        blocks_tr = [X.values[tr], Ztr]
        blocks_va = [X.values[va], Zva]
        if cfg in ("photo", "both"):
            blocks_tr.append(np.stack([photo_pred[tr], has_img[tr]], axis=1))
            blocks_va.append(np.stack([photo_pred[va], has_img[va]], axis=1))
        if cfg in ("pca", "both"):
            blocks_tr.append(Ptr)
            blocks_va.append(Pva)
        Xtr = np.hstack(blocks_tr)
        Xva = np.hstack(blocks_va)
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                              min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                              random_state=seed * 10 + fi, verbose=-1)
        m.fit(Xtr, y[tr])
        o[va] = m.predict(Xva, num_iteration=m.best_iteration_)
        fi += 1
    idx = np.argsort(-o)[:100]
    return {"p_at_100": round(float(urgent[idx].mean()), 4),
            "auc": round(float(roc_auc_score(urgent, o)), 4),
            "spearman": round(float(spearmanr(o, y).statistic), 4)}

SEEDS = (1, 2, 3, 4, 5)
results = {}
for cfg, tag in [("none", "base+sent+svd64"), ("photo", "+photo_pred"),
                 ("pca", "+img_pca64"), ("both", "+both")]:
    runs = [run(s, cfg) for s in SEEDS]
    mean = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}
    results[tag] = {"runs": runs, "mean": mean,
                    "p100_std": round(float(np.std([r["p_at_100"] for r in runs])), 4)}
    print(f"{tag:20s} P@100={mean['p_at_100']:.3f} AUC={mean['auc']:.4f} sp={mean['spearman']:.4f}",
          flush=True)

ref = results["base+sent+svd64"]["mean"]["p_at_100"]
best_tag = max(results, key=lambda t: results[t]["mean"]["p_at_100"])
gain = results[best_tag]["mean"]["p_at_100"] - ref
results["decision"] = {"rule": "adopt photo features if 5-seed mean P@100 gain > 0.015",
                       "best": best_tag, "gain": round(float(gain), 4),
                       "winner": best_tag if gain > 0.015 else "base+sent+svd64"}
print(f"DECISION: best={best_tag} gain={gain:+.4f} -> {results['decision']['winner']}")

(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
