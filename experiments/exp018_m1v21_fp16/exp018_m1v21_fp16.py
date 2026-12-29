"""exp018: M1 v2.1 —— fp16 训练-部署一致性重训

背景：M1 v2 的照片特征（photo_pred/has_img/PCA64）用 fp32 logits 训练，
浏览器端是 fp16 ONNX logits → 端到端 urgency 漂移 max 0.220/4（≈5%）。
本实验用 fp16 数值口径重提特征、重训、重导出，消除训练-部署分布偏移。

协议：
1. fp16 提取：GPU model.half()（fp16 权重+激活，浏览器 wasm fp16 的数值代理）
   跑全量 14993 张 B0@384+hflip TTA -> img_logits_fp16.npy。
2. OOF 对照：both 配置（tabular+svd64+photo，PCA 折内拟合 on fp16 logits），
   5-seed 均值 vs exp016 fp32 both（0.908）。合格线：P@100 均值下降 <= 0.015。
3. 全量重训 + 导出：exp017 同构（tfidf 不变；PCA/tfidf 全量拟合；资产覆盖 app/mvp）。
4. 端到端校验：ORT CPU 加载部署 fp16 M2 ONNX 对 12 只 demo 图提特征（fp16 权重口径）
   -> 组装 154 维 -> M1 v2.1 ONNX 打分，对比 torch-half 训练口径直算。
   目标 max|diff| < 0.05（修复前 0.220）。
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp018_m1v21_fp16"
APP = ROOT / "app" / "mvp"
IMG_DIR = ROOT / "data" / "petfinder-adoption-prediction" / "train_images"
OUT.mkdir(parents=True, exist_ok=True)
FCACHE = OUT / "img_logits_fp16.npy"

BASE = ["type", "age_log", "breed1", "gender", "maturity", "furlen", "vaccinated",
        "dewormed", "sterilized", "health", "quantity", "fee_log", "has_fee", "state",
        "photoamt", "videoamt", "desc_len", "name_exists"]
SENT = ["sent_score", "sent_magnitude", "sent_max_score", "sent_min_score",
        "sent_n_sents", "sent_score_std"]
COLS = BASE + SENT

df = pd.read_csv(ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv")
Xtab = pd.read_csv(ROOT / "experiments" / "exp003_feature_enhancement" / "features_cache.csv",
                   index_col=0)[COLS]
y = df["AdoptionSpeed"].values.astype(float)
urgent = (y >= 3).astype(int)
groups = df["RescuerID"].values
texts = df["Description"].fillna("").astype(str).values
assert len(Xtab) == len(df) == 14993

# ---------- 1. fp16 logits 提取（GPU） ----------
if FCACHE.exists():
    L = np.load(FCACHE)
    print(f"fp16 logits cache {L.shape}", flush=True)
else:
    import cv2
    import torch
    import torchvision
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    IMG = 384
    device = "cuda"
    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").to(device).eval().half()

    def imread_half(path):
        im = cv2.imread(str(path))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        im = (im - MEAN) / STD
        return torch.from_numpy(im.transpose(2, 0, 1)).half()

    L = np.zeros((len(df), 1000), dtype=np.float32)
    batch, ids = [], []

    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(device)
        with torch.no_grad():
            f = model(x)
            f2 = model(x.flip(-1))
        L[ids] = ((f + f2) / 2).float().cpu().numpy()
        batch.clear(); ids.clear()

    t0 = time.time()
    n_missing = 0
    for i, pid in enumerate(df["PetID"].values):
        p = IMG_DIR / f"{pid}-1.jpg"
        if p.exists():
            batch.append(imread_half(p)); ids.append(i)
        else:
            n_missing += 1
        if len(batch) == 48:
            flush()
            if (i // 48) % 30 == 0:
                print(f"  imgs {i}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    flush()
    np.save(FCACHE, L)
    print(f"fp16 logits done {L.shape} missing={n_missing} ({time.time()-t0:.0f}s)", flush=True)

ridge = json.loads((APP / "m2_ridge_head.json").read_text())
photo_pred = np.clip(L @ np.array(ridge["coef"], np.float32) + ridge["intercept"], 1, 100).astype(np.float32)
has_img = (np.abs(L).sum(1) > 0).astype(np.float32)

gkf = list(GroupKFold(n_splits=5).split(Xtab, y, groups=groups))

# 折内 PCA（fp16 logits）+ 折内文本 SVD（同 exp016 协议）
fold_pca, fold_text = [], []
t0 = time.time()
for tr, va in gkf:
    pca = PCA(n_components=64, random_state=0)
    Ptr = pca.fit_transform(L[tr]).astype(np.float32)
    Pva = pca.transform(L[va]).astype(np.float32)
    fold_pca.append((tr, va, Ptr, Pva))
    tfv = TfidfVectorizer(max_features=20000, stop_words="english", min_df=3, ngram_range=(1, 2))
    svd = TruncatedSVD(n_components=64, random_state=0)
    Ztr = svd.fit_transform(tfv.fit_transform(texts[tr])).astype(np.float32)
    Zva = svd.transform(tfv.transform(texts[va])).astype(np.float32)
    fold_text.append((tr, va, Ztr, Zva))
print(f"folds done ({time.time()-t0:.0f}s)", flush=True)

def run_oof(seed):
    o = np.zeros(len(y))
    for fi, ((tr, va, Ztr, Zva), (tr2, va2, Ptr, Pva)) in enumerate(zip(fold_text, fold_pca)):
        Xtr = np.hstack([Xtab.values[tr], Ztr,
                         np.stack([photo_pred[tr], has_img[tr]], 1), Ptr])
        Xva = np.hstack([Xtab.values[va], Zva,
                         np.stack([photo_pred[va], has_img[va]], 1), Pva])
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                              min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                              random_state=seed * 10 + fi, verbose=-1)
        m.fit(Xtr, y[tr])
        o[va] = m.predict(Xva, num_iteration=m.best_iteration_)
    idx = np.argsort(-o)[:100]
    return {"p_at_100": round(float(urgent[idx].mean()), 4),
            "auc": round(float(roc_auc_score(urgent, o)), 4),
            "spearman": round(float(spearmanr(o, y).statistic), 4)}

results = {}
runs = [run_oof(s) for s in (1, 2, 3, 4, 5)]
mean = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}
results["oof_fp16_both"] = {"runs": runs, "mean": mean,
                            "p100_std": round(float(np.std([r["p_at_100"] for r in runs])), 4)}
ref = 0.908
drop = round(ref - mean["p_at_100"], 4)
results["oof_gate"] = {"ref_fp32_both": ref, "drop": drop,
                       "pass": bool(drop <= 0.015)}
print(f"OOF fp16 both: P@100={mean['p_at_100']:.3f} AUC={mean['auc']:.4f} sp={mean['spearman']:.4f} "
      f"(fp32 ref {ref}, drop {drop})", flush=True)

# ---------- 3. 全量重训 + 导出（fp16 特征口径） ----------
tfv_full = TfidfVectorizer(max_features=20000, stop_words="english", min_df=3, ngram_range=(1, 2))
svd_full = TruncatedSVD(n_components=64, random_state=0)
Zf = svd_full.fit_transform(tfv_full.fit_transform(texts)).astype(np.float32)
pca_full = PCA(n_components=64, random_state=0)
Pf = pca_full.fit_transform(L).astype(np.float32)
pp = photo_pred
Xfull = np.hstack([Xtab.values, Zf, pp[:, None], has_img[:, None], Pf]).astype(np.float32)
print("Xfull", Xfull.shape, flush=True)

m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                      feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                      min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                      random_state=42, verbose=-1)
m.fit(Xfull, y)
p_py = m.predict(Xfull)

from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
import onnx
onnx_model = convert_lightgbm(
    m.booster_, initial_types=[("float_input", FloatTensorType([None, Xfull.shape[1]]))],
    zipmap=False, target_opset=15)
onnx.save(onnx_model, str(APP / "m1_triage.onnx"))

import onnxruntime as ort
sess = ort.InferenceSession(str(APP / "m1_triage.onnx"), providers=["CPUExecutionProvider"])
p_onnx = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: Xfull[i:i+512]})[0].ravel()
                         for i in range(0, len(Xfull), 512)])
align = float(np.max(np.abs(p_py - p_onnx)))

vocab = {k: int(v) for k, v in tfv_full.vocabulary_.items()}
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
(APP / "text_vocab.json").write_text(json.dumps(
    {"n_docs": len(texts), "vocab": vocab, "idf": [round(float(x), 6) for x in tfv_full.idf_],
     "stop_words": sorted(ENGLISH_STOP_WORDS)}, ensure_ascii=False), encoding="utf-8")
(APP / "m1_feature_order.json").write_text(json.dumps(COLS), encoding="utf-8")
(APP / "text_proj.f16.bin").write_bytes(svd_full.components_.T.astype(np.float16).tobytes())
(APP / "img_proj.f32.bin").write_bytes(pca_full.components_.astype(np.float32).tobytes())
(APP / "img_mean.f32.bin").write_bytes(pca_full.mean_.astype(np.float32).tobytes())

# ---------- 4. 端到端校验（部署 fp16 M2 ONNX -> 组装 -> M1 v2.1） ----------
demo = json.load(open(APP / "demo_data.json", encoding="utf-8"))
pos_of = {pid: i for i, pid in enumerate(df["PetID"].values)}
sess16 = ort.InferenceSession(str(APP / "m2_feature_b0_384_fp16.onnx"), providers=["CPUExecutionProvider"])
import cv2, torch
Mm = np.array([0.485, 0.456, 0.406], np.float32); Sd = np.array([0.229, 0.224, 0.225], np.float32)
diffs = []
for p in demo["pets"]:
    i = pos_of[p["pet_id"]]
    im = cv2.imread(str(APP / p["img"]))
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (384, 384), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = torch.from_numpy(((im - Mm) / Sd).transpose(2, 0, 1))[None].float()
    with torch.no_grad():
        f1 = sess16.run(None, {"input": x.numpy()})[0]
        f2 = sess16.run(None, {"input": x.flip(-1).numpy()})[0]
    lg = ((f1 + f2) / 2).ravel()
    pp16 = float(np.clip(lg @ np.array(ridge["coef"], np.float32) + ridge["intercept"], 1, 100))
    p16 = (pca_full.components_ @ (lg - pca_full.mean_)).astype(np.float32)
    v = Xtab.values[i].copy()
    v[Xtab.columns.get_loc("desc_len")] = len(p["desc"] or "")
    xb = np.hstack([v, Zf[i], [pp16, 1.0], p16]).astype(np.float32)
    b = float(sess.run(None, {sess.get_inputs()[0].name: xb[None]})[0].ravel()[0])
    diffs.append(abs(b - p_py[i]))
e2e = float(max(diffs))
results["deploy"] = {
    "onnx_align_max_abs_diff": align,
    "e2e_max_abs_diff": e2e, "e2e_before": 0.220, "pass": bool(e2e < 0.05),
    "assets_kb": {f.name: round(f.stat().st_size / 1024, 1) for f in
                  [APP / "m1_triage.onnx", APP / "text_vocab.json", APP / "text_proj.f16.bin",
                   APP / "img_proj.f32.bin", APP / "img_mean.f32.bin", APP / "m1_feature_order.json"]},
}
print(f"onnx align {align:.2e} | e2e max|diff| = {e2e:.4f} (before 0.220)", flush=True)

(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(results["deploy"], ensure_ascii=False, indent=2))
