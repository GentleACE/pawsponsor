# -*- coding: utf-8 -*-
"""exp021: pipeline hygiene — permutation null check (154-dim M1) + counterfactual photo uplift.

Part A: 打乱 y 训练（2 seeds）、原 y 检验：AUC/P@100 应回到随机水平。
        若偏离 -> pipeline 带隐性泄漏，全部结论冻结。
Part B: photoamt 1->4 / 4->1 反事实重打分（24 维 OOF），量化 Photo Boost 叙事。
        口径：observational counterfactual（关联非因果），note.md 已预注册。
特征构建与 exp018 完全同构（features_cache + fp16 logits + fold-internal SVD/PCA）。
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
OUT = ROOT / "experiments" / "exp021_pipeline_hygiene"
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
urgent = (y >= 3).astype(int)
groups = df["RescuerID"].values
texts = df["Description"].fillna("").astype(str).values
assert len(Xtab) == len(df) == 14993

L = np.load(ROOT / "experiments" / "exp018_m1v21_fp16" / "img_logits_fp16.npy")
ridge = json.loads((APP / "m2_ridge_head.json").read_text())
photo_pred = np.clip(L @ np.array(ridge["coef"], np.float32) + ridge["intercept"], 1, 100).astype(np.float32)
has_img = (np.abs(L).sum(1) > 0).astype(np.float32)
print(f"logits {L.shape} | has_img {has_img.mean():.3f}", flush=True)

# ---------- fold-internal 特征（一次构建，全实验复用） ----------
gkf = list(GroupKFold(n_splits=5).split(Xtab, y, groups=groups))
fold_text, fold_pca = [], []
t0 = time.time()
for tr, va in gkf:
    tfv = TfidfVectorizer(max_features=20000, stop_words="english", min_df=3, ngram_range=(1, 2))
    svd = TruncatedSVD(n_components=64, random_state=0)
    Ztr = svd.fit_transform(tfv.fit_transform(texts[tr])).astype(np.float32)
    Zva = svd.transform(tfv.transform(texts[va])).astype(np.float32)
    fold_text.append((Ztr, Zva))
    pca = PCA(n_components=64, random_state=0)
    Ptr = pca.fit_transform(L[tr]).astype(np.float32)
    Pva = pca.transform(L[va]).astype(np.float32)
    fold_pca.append((Ptr, Pva))
print(f"fold features done ({time.time()-t0:.0f}s)", flush=True)

def assemble(fi, part, photo_override=None):
    """154 维拼装: [tab24 | text64 | photo_pred, has_img | pca64]。photo_override 覆盖 photoamt。"""
    tr, va = gkf[fi]
    Ztr, Zva = fold_text[fi]
    Ptr, Pva = fold_pca[fi]
    src = Xtab.values[part]
    if photo_override is not None:
        src = src.copy()
        src[:, COLS.index("photoamt")] = photo_override
    return np.hstack([src, (Ztr if part is tr else Zva),
                      np.stack([photo_pred[part], has_img[part]], 1),
                      (Ptr if part is tr else Pva)]).astype(np.float32)

def train_fold(fi, y_target, seed):
    tr, va = gkf[fi]
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                          min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                          random_state=seed * 10 + fi, verbose=-1)
    m.fit(assemble(fi, tr), y_target[tr])
    return m

def oof_scores(models, y_target=None):
    o = np.zeros(len(y))
    for fi, m in enumerate(models):
        o[gkf[fi][1]] = m.predict(assemble(fi, gkf[fi][1]))
    # 检验指标永远用原 y（null check 的检验力所在）
    idx = np.argsort(-o)[:100]
    return o, {"p_at_100": round(float(urgent[idx].mean()), 4),
               "auc": round(float(roc_auc_score(urgent, o)), 4),
               "spearman": round(float(spearmanr(o, y).statistic), 4)}

results = {}

# ---------- Part A: permutation null ----------
print("== Part A: permutation null check ==", flush=True)
# 对照组：真 y，seed 1（exp018 同口径）
t0 = time.time()
models_real = [train_fold(fi, y, 1) for fi in range(5)]
_, real_mets = oof_scores(models_real)
results["control_real_y_seed1"] = real_mets
print(f"control (real y)  : P@100={real_mets['p_at_100']} AUC={real_mets['auc']} ({time.time()-t0:.0f}s)", flush=True)

null_runs = []
for perm_seed in (43, 44):
    t0 = time.time()
    rng = np.random.default_rng(perm_seed)
    y_perm = rng.permutation(y)
    models_p = [train_fold(fi, y_perm, perm_seed) for fi in range(5)]
    _, mets = oof_scores(models_p)
    mets["pass"] = bool(0.45 <= mets["auc"] <= 0.55 and 0.40 <= mets["p_at_100"] <= 0.60)
    null_runs.append({"perm_seed": perm_seed, **mets})
    print(f"null   (seed {perm_seed}): P@100={mets['p_at_100']} AUC={mets['auc']} pass={mets['pass']} ({time.time()-t0:.0f}s)", flush=True)
results["part_a_null"] = {"runs": null_runs,
                          "all_pass": bool(all(r["pass"] for r in null_runs)),
                          "criteria": "auc in [0.45,0.55] AND p_at_100 in [0.40,0.60] per seed (evaluated against TRUE y)"}

# ---------- Part B: counterfactual photo uplift (24-dim OOF) ----------
print("== Part B: counterfactual photo uplift ==", flush=True)
t0 = time.time()
PA_IDX = COLS.index("photoamt")
o_orig = np.zeros(len(y)); o_up = np.zeros(len(y)); o_dn = np.zeros(len(y))
for fi, (tr, va) in enumerate(gkf):
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                          min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                          random_state=70 + fi, verbose=-1)
    m.fit(Xtab.values[tr], y[tr])
    base_va = Xtab.values[va]
    o_orig[va] = m.predict(base_va)
    up = base_va.copy(); up[:, PA_IDX] = 4.0
    dn = base_va.copy(); dn[:, PA_IDX] = 1.0
    o_up[va] = m.predict(up)
    o_dn[va] = m.predict(dn)
print(f"24-dim OOF done ({time.time()-t0:.0f}s)", flush=True)

def cf_block(o_a, o_b, label):
    d = o_a - o_b
    return {"mean_speed_a": round(float(o_a.mean()), 4), "mean_speed_b": round(float(o_b.mean()), 4),
            "delta_mean_speed": round(float(d.mean()), 4),
            "lw_share_a": round(float((o_a >= 3).mean()), 4), "lw_share_b": round(float((o_b >= 3).mean()), 4),
            "delta_lw_share_pp": round(float((o_b >= 3).mean() - (o_a >= 3).mean()) * 100, 2),
            "pct_faster": round(float((d > 0).mean()), 4),   # d>0 => 覆盖后预测更小 => faster（标签修正）
            "pct_changed": round(float((d != 0).mean()), 4),
            "pct_slower": round(float((d < 0).mean()), 4)}

pa1 = Xtab.values[:, PA_IDX] <= 1
results["part_b_counterfactual"] = {
    "photoamt_1to4_all": cf_block(o_orig, o_up, "all"),
    "photoamt_1to4_poor_photo_subset": {k: v for k, v in cf_block(o_orig[pa1], o_up[pa1], "pa<=1").items()},
    "photoamt_4to1_all": cf_block(o_orig, o_dn, "all-reverse"),
    "monotone_check": {"up_is_faster": bool((o_up - o_orig).mean() < 0),
                       "dn_is_slower": bool((o_dn - o_orig).mean() > 0)},
    "caveat": "observational counterfactual on model associations; NOT a causal intervention estimate",
}
b = results["part_b_counterfactual"]
print("photoamt 1->4 (all):  speed", b["photoamt_1to4_all"]["mean_speed_a"], "->",
      b["photoamt_1to4_all"]["mean_speed_b"], "| long-wait share",
      b["photoamt_1to4_all"]["lw_share_a"], "->", b["photoamt_1to4_all"]["lw_share_b"], flush=True)
print("photoamt 4->1 (all):  speed", b["photoamt_4to1_all"]["mean_speed_a"], "->",
      b["photoamt_4to1_all"]["mean_speed_b"], "| monotone:",
      b["monotone_check"], flush=True)

(OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("saved results.json", flush=True)
