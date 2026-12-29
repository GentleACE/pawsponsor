"""exp015: TF-IDF+SVD 描述文本特征（在 exp014 胜者 base+sent 上增量消融）

协议（先于结果固定）：
- 文本：train.csv Description（缺失 -> ""）。英文。
- 表示：TfidfVectorizer(max_features=20000, stop_words="english", min_df=3,
  ngram_range=(1,2)) -> TruncatedSVD(n_components=64)。
- 防泄漏：TF-IDF 词典与 SVD 投影在**每折训练集内**拟合（GroupKFold(5) 划分固定，
  每折拟合一次、5 个 bagging seed 复用该折内表示）。
- 对照：base+sent（exp014 胜者，5-seed 均值 P@100=0.866）。
- 增量配置：base+sent+svd（24+64=88 特征）。
- 决策规则：5-seed 均值 P@100 提升 > 0.015 才纳入（纳入代价：词典+投影矩阵
  部署体积）；否则维持 base+sent。对照运行复用 exp014 的 5-seed 结果（同代码路径）。
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp015_text_features"
OUT.mkdir(parents=True, exist_ok=True)

BASE = ["type", "age_log", "breed1", "gender", "maturity", "furlen", "vaccinated",
        "dewormed", "sterilized", "health", "quantity", "fee_log", "has_fee", "state",
        "photoamt", "videoamt", "desc_len", "name_exists"]
SENT = ["sent_score", "sent_magnitude", "sent_max_score", "sent_min_score",
        "sent_n_sents", "sent_score_std"]
COLS = BASE + SENT

df = pd.read_csv(ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv")
X = pd.read_csv(ROOT / "experiments" / "exp003_feature_enhancement" / "features_cache.csv",
                index_col=0)[COLS]
assert len(X) == len(df) == 14993
y = df["AdoptionSpeed"].values.astype(float)
urgent = (y >= 3).astype(int)
groups = df["RescuerID"].values
texts = df["Description"].fillna("").astype(str).values

gkf = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

# ---- 折内拟合文本表示（5 折 × 1 次）----
t0 = time.time()
fold_text = []  # [(tr, va, Xtr_txt, Xva_txt)]
for tr, va in gkf:
    tfv = TfidfVectorizer(max_features=20000, stop_words="english", min_df=3,
                          ngram_range=(1, 2))
    dtm_tr = tfv.fit_transform(texts[tr])
    dtm_va = tfv.transform(texts[va])
    svd = TruncatedSVD(n_components=64, random_state=0)
    Ztr = svd.fit_transform(dtm_tr).astype(np.float32)
    Zva = svd.transform(dtm_va).astype(np.float32)
    fold_text.append((tr, va, Ztr, Zva))
    print(f"fold svd done ({time.time()-t0:.0f}s) evr={svd.explained_variance_ratio_.sum():.3f}",
          flush=True)

# ---- LGBM：tabular only vs tabular+svd，5 seeds ----
def run(seed, with_text):
    o = np.zeros(len(y))
    for fi, (tr, va, Ztr, Zva) in enumerate(fold_text):
        if with_text:
            Xtr = np.hstack([X.values[tr], Ztr])
            Xva = np.hstack([X.values[va], Zva])
        else:
            Xtr, Xva = X.values[tr], X.values[va]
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


SEEDS = (1, 2, 3, 4, 5)
results = {}
for tag, wt in {"base+sent": False, "base+sent+svd64": True}.items():
    runs = [run(s, wt) for s in SEEDS]
    mean = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}
    results[tag] = {"runs": runs, "mean": mean,
                    "p100_std": round(float(np.std([r["p_at_100"] for r in runs])), 4)}
    print(f"{tag:20s} P@100={mean['p_at_100']:.3f} AUC={mean['auc']:.4f} sp={mean['spearman']:.4f}",
          flush=True)

gain = results["base+sent+svd64"]["mean"]["p_at_100"] - results["base+sent"]["mean"]["p_at_100"]
results["decision"] = {
    "rule": "adopt text features if 5-seed mean P@100 gain > 0.015",
    "gain": round(float(gain), 4),
    "winner": "base+sent+svd64" if gain > 0.015 else "base+sent",
}
print(f"DECISION: gain={gain:+.4f} -> {results['decision']['winner']}")

(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
