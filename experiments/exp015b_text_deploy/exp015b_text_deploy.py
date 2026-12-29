"""exp015b: 文本表示部署降配消融（20000 词/SVD64 vs 8000 词/SVD32）

协议：同 exp015（GroupKFold 折内拟合，5-seed 均值 P@100），在 base+sent 上：
  A) max_features=20000, svd=64（exp015 定稿口径，参照值 0.890）
  B) max_features=8000, svd=32（部署友好：投影 1.0MB fp32 + 词典 ~150KB）
决策：B 相对 A 损失 <= 0.005 则用 B（部署体积减半以上）；否则用 A。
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
OUT = ROOT / "experiments" / "exp015b_text_deploy"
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
y = df["AdoptionSpeed"].values.astype(float)
urgent = (y >= 3).astype(int)
groups = df["RescuerID"].values
texts = df["Description"].fillna("").astype(str).values
gkf = list(GroupKFold(n_splits=5).split(X, y, groups=groups))


def build_fold_text(max_feat, n_comp):
    out = []
    for tr, va in gkf:
        tfv = TfidfVectorizer(max_features=max_feat, stop_words="english", min_df=3,
                              ngram_range=(1, 2))
        svd = TruncatedSVD(n_components=n_comp, random_state=0)
        Ztr = svd.fit_transform(tfv.fit_transform(texts[tr])).astype(np.float32)
        Zva = svd.transform(tfv.transform(texts[va])).astype(np.float32)
        out.append((tr, va, Ztr, Zva))
    return out


def run(fold_text, seed):
    o = np.zeros(len(y))
    for fi, (tr, va, Ztr, Zva) in enumerate(fold_text):
        Xtr = np.hstack([X.values[tr], Ztr])
        Xva = np.hstack([X.values[va], Zva])
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                              min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                              random_state=seed * 10 + fi, verbose=-1)
        m.fit(Xtr, y[tr])
        o[va] = m.predict(Xva, num_iteration=m.best_iteration_)
    idx = np.argsort(-o)[:100]
    return round(float(urgent[idx].mean()), 4)


results = {}
for tag, (mf, nc) in {"A_20000x64": (20000, 64), "B_8000x32": (8000, 32)}.items():
    t0 = time.time()
    ft = build_fold_text(mf, nc)
    runs = [run(ft, s) for s in (1, 2, 3, 4, 5)]
    results[tag] = {"mean_p100": round(float(np.mean(runs)), 4),
                    "std": round(float(np.std(runs)), 4),
                    "deploy_size_est_mb": round(mf * nc * 4 / 1048576, 2)}
    print(f"{tag}: P@100={results[tag]['mean_p100']:.3f}±{results[tag]['std']:.3f} "
          f"(proj {results[tag]['deploy_size_est_mb']}MB, {time.time()-t0:.0f}s)", flush=True)

loss = results["A_20000x64"]["mean_p100"] - results["B_8000x32"]["mean_p100"]
results["decision"] = {"rule": "use B if loss <= 0.005", "loss": round(float(loss), 4),
                       "winner": "B_8000x32" if loss <= 0.005 else "A_20000x64"}
print(f"DECISION: loss={loss:+.4f} -> {results['decision']['winner']}")

(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
