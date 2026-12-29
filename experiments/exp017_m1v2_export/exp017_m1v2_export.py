"""exp017: M1 v2 部署导出（154 维：tabular24 + text_svd64 + photo_pred/has_img + img_pca64）

部署资产：
1. m1_triage.onnx：全量重训 LGBMRegressor(400/31, seed=42) on 154 维 -> ONNX + ORT 对齐校验
2. text_vocab.json：{vocab: word->idx, idf: [...], n_docs}（sklearn TfidfVectorizer 全量拟合）
3. text_proj.f16.bin：SVD(64) components_ 转置 (20000,64) fp16（JS 手动解码）
4. img_proj.f32.bin：PCA(64) components_ (64,1000) fp32（JS 直接 Float32Array）
5. JS 管线模拟校验：用 numpy 按 JS 计算路径复算 200 样本的 svd/pca 特征，与 sklearn 直算对比

OOF 与部署口径说明：OOF 指标（exp014-016）用折内拟合表示（防泄漏）；部署资产按标准
做法在全量数据上拟合（无标签参与，仅特征表示）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp017_m1v2_export"
APP = ROOT / "app" / "mvp"
OUT.mkdir(parents=True, exist_ok=True)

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
texts = df["Description"].fillna("").astype(str).values
L = np.load(ROOT / "experiments" / "exp016_photo_features" / "img_logits.npy")
assert len(Xtab) == len(df) == len(L) == 14993

# ---------- 部署表示：全量拟合 ----------
tfv = TfidfVectorizer(max_features=20000, stop_words="english", min_df=3, ngram_range=(1, 2))
dtm = tfv.fit_transform(texts)
svd = TruncatedSVD(n_components=64, random_state=0)
Z = svd.fit_transform(dtm).astype(np.float32)

pca = PCA(n_components=64, random_state=0)
P = pca.fit_transform(L).astype(np.float32)

ridge = json.loads((APP / "m2_ridge_head.json").read_text())
photo_pred = np.clip(L @ np.array(ridge["coef"], dtype=np.float32) + ridge["intercept"],
                     1, 100).astype(np.float32)
has_img = (np.abs(L).sum(axis=1) > 0).astype(np.float32)

Xfull = np.hstack([Xtab.values, Z, photo_pred[:, None], has_img[:, None], P]).astype(np.float32)
print("Xfull", Xfull.shape)

# ---------- LGBM 全量 -> ONNX ----------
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

# ---------- 资产导出 ----------
vocab = {k: int(v) for k, v in tfv.vocabulary_.items()}
idf = tfv.idf_
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
(APP / "text_vocab.json").write_text(json.dumps(
    {"n_docs": len(texts), "vocab": vocab, "idf": [round(float(x), 6) for x in idf],
     "stop_words": sorted(ENGLISH_STOP_WORDS)},
    ensure_ascii=False), encoding="utf-8")
(APP / "m1_feature_order.json").write_text(json.dumps(COLS), encoding="utf-8")
(APP / "text_proj.f16.bin").write_bytes(svd.components_.T.astype(np.float16).tobytes())  # (20000,64)
(APP / "img_proj.f32.bin").write_bytes(pca.components_.astype(np.float32).tobytes())     # (64,1000)
(APP / "img_mean.f32.bin").write_bytes(pca.mean_.astype(np.float32).tobytes())           # (1000,)

# ---------- JS 管线模拟校验（200 样本） ----------
import re
STOP = set(__import__("sklearn").feature_extraction.text.ENGLISH_STOP_WORDS)
tok_re = re.compile(r"\b\w\w+\b")

def js_sim(text):
    toks = [t for t in tok_re.findall(text.lower()) if t not in STOP]
    counts = {}
    keys = []
    for t in toks:
        keys.append(t)
    for t in toks:
        counts[t] = counts.get(t, 0) + 1
    for i in range(len(toks) - 1):
        g = toks[i] + " " + toks[i + 1]
        counts[g] = counts.get(g, 0) + 1
        keys.append(g)
    v = np.zeros(len(vocab), dtype=np.float32)
    for k, c in counts.items():
        j = vocab.get(k)
        if j is not None:
            v[j] = c * idf[j]
    n = np.linalg.norm(v)
    if n > 0:
        v /= n
    return v

idx_test = np.random.RandomState(0).choice(len(df), 200, replace=False)
max_z, max_p = 0.0, 0.0
for i in idx_test:
    v = js_sim(texts[i])
    z_js = (v @ svd.components_.T.astype(np.float32)).ravel()
    max_z = max(max_z, float(np.max(np.abs(z_js - Z[i]))))
    p_js = (pca.components_ @ (L[i] - pca.mean_)).ravel()  # PCA transform 含中心化
    max_p = max(max_p, float(np.max(np.abs(p_js - P[i]))))

sizes = {f.name: round(f.stat().st_size / 1024, 1)
         for f in [APP / "m1_triage.onnx", APP / "text_vocab.json",
                   APP / "text_proj.f16.bin", APP / "img_proj.f32.bin",
                   APP / "img_mean.f32.bin"]}
results = {
    "feature_set": {"tabular": COLS, "text_svd": 64, "photo_pred": 1, "has_img": 1, "img_pca": 64,
                    "total": int(Xfull.shape[1])},
    "onnx_align_max_abs_diff": align,
    "js_sim_max_abs_diff": {"text_svd": max_z, "img_pca": max_p},
    "deploy_assets_kb": sizes,
    "deploy_total_mb": round(sum(sizes.values()) / 1024, 2),
    "pass": bool(align < 1e-4 and max_z < 0.02 and max_p < 0.02),
}
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(results, ensure_ascii=False, indent=2))
