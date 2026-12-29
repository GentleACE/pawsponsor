"""exp019: 筹款漏斗模拟 —— Impact 定量实验（协议见 note.md，先于运行定稿）

对比"无紧迫度信号排序" vs "M1 v2.1 OOF 紧迫度排序"下，长等待宠物（真值 speed>=3）
获得的模拟筹款额（$/1,000 访客）。含 K×λ×p 敏感性网格 + 蒙特卡洛 95% 区间。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp019_donation_funnel"
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figs"
FIG.mkdir(exist_ok=True)

# ---------- 数据与特征（协议与 exp018 逐项一致） ----------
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
longwait = (y >= 3)
groups = df["RescuerID"].values
texts = df["Description"].fillna("").astype(str).values
L = np.load(ROOT / "experiments" / "exp018_m1v21_fp16" / "img_logits_fp16.npy")
ridge = json.loads((ROOT / "app" / "mvp" / "m2_ridge_head.json").read_text())
photo_pred = np.clip(L @ np.array(ridge["coef"], np.float32) + ridge["intercept"], 1, 100).astype(np.float32)
has_img = (np.abs(L).sum(1) > 0).astype(np.float32)
assert len(Xtab) == 14993 and L.shape == (14993, 1000)

# ---------- OOF 紧迫度分数（seed 42，exp018 协议复刻） ----------
gkf = list(GroupKFold(n_splits=5).split(Xtab, y, groups=groups))
fold_pca, fold_text = [], []
for tr, va in gkf:
    pca = PCA(n_components=64, random_state=0)
    Ptr = pca.fit_transform(L[tr]).astype(np.float32)
    Pva = pca.transform(L[va]).astype(np.float32)
    fold_pca.append((Ptr, Pva))
    tfv = TfidfVectorizer(max_features=20000, stop_words="english", min_df=3, ngram_range=(1, 2))
    svd = TruncatedSVD(n_components=64, random_state=0)
    Ztr = svd.fit_transform(tfv.fit_transform(texts[tr])).astype(np.float32)
    Zva = svd.transform(tfv.transform(texts[va])).astype(np.float32)
    fold_text.append((Ztr, Zva))

oof = np.zeros(len(y))
for fi, ((tr, va), (Ptr, Pva), (Ztr, Zva)) in enumerate(zip(gkf, fold_pca, fold_text)):
    Xtr = np.hstack([Xtab.values[tr], Ztr, np.stack([photo_pred[tr], has_img[tr]], 1), Ptr])
    Xva = np.hstack([Xtab.values[va], Zva, np.stack([photo_pred[va], has_img[va]], 1), Pva])
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                          min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                          random_state=42 * 10 + fi, verbose=-1)
    m.fit(Xtr, y[tr])
    oof[va] = m.predict(Xva, num_iteration=m.best_iteration_)
np.save(OUT / "oof_scores.npy", oof)

p100 = float((longwait[np.argsort(-oof)[:100]]).mean())
p10 = float((longwait[np.argsort(-oof)[:10]]).mean())
auc = float(roc_auc_score(longwait.astype(int), oof))
print(f"OOF sanity: P@100={p100:.3f} P@10={p10:.2f} AUC={auc:.4f}", flush=True)

# ---------- 漏斗模拟 ----------
POOL_RATE = float(longwait.mean())          # 无信号策略的解析期望
GIFT = 25.0
VISITORS = 1000
N_SIM = 300
order_m1 = np.argsort(-oof)                  # M1 策略固定排序

def attn_weights(K, lam):
    w = np.exp(-lam * np.arange(K))
    return w / w.sum()

def share_m1(K, lam):
    w = attn_weights(K, lam)
    return float(w @ longwait[order_m1[:K]])  # 解析期望

def share_nosignal_mc(K, lam, rng):
    """无信号：每次模拟一条随机排列的注意力加权份额（解析期望=POOL_RATE，仅用于区间）"""
    shares = np.empty(N_SIM)
    for s in range(N_SIM):
        perm = rng.permutation(len(y))
        shares[s] = attn_weights(K, lam) @ longwait[perm[:K]]
    return shares

results = {"pool_longwait_rate": round(POOL_RATE, 4), "oof": {"p_at_100": round(p100, 3),
           "p_at_10": round(p10, 2), "auc": round(auc, 4)},
           "params": {"visitors": VISITORS, "gift_usd": GIFT, "n_sim": N_SIM,
                      "K": [6, 12, 20], "lambda": [0, 0.1, 0.3], "p_donate": [0.008, 0.013, 0.02]}}

# 中心情景（K=12, λ=0.1, p=0.013）：解析期望 + 蒙特卡洛 95% 区间
Kc, lam_c, p_c = 12, 0.1, 0.013
s_m1 = share_m1(Kc, lam_c)
rng = np.random.default_rng(42)
s_ns = share_nosignal_mc(Kc, lam_c, rng)
don = rng.binomial(VISITORS, p_c, size=N_SIM)
usd_m1 = don * GIFT * s_m1
usd_ns = don * GIFT * s_ns
exp_total = VISITORS * p_c * GIFT

central = {
    "scenario": "K=12, lambda=0.1, p=1.3%",
    "m1_share_longwait": round(s_m1, 4),
    "nosignal_share_expected": round(POOL_RATE, 4),
    "uplift_ratio": round(s_m1 / POOL_RATE, 3),
    "exp_usd_total_per_1k_visitors": round(exp_total, 1),
    "usd_to_longwait_m1": {"expected": round(exp_total * s_m1, 1),
                           "ci95": [round(float(np.percentile(usd_m1, 2.5)), 1),
                                    round(float(np.percentile(usd_m1, 97.5)), 1)]},
    "usd_to_longwait_nosignal": {"expected": round(exp_total * POOL_RATE, 1),
                                 "ci95": [round(float(np.percentile(usd_ns, 2.5)), 1),
                                          round(float(np.percentile(usd_ns, 97.5)), 1)]},
}
results["central"] = central
print("CENTRAL:", json.dumps(central, ensure_ascii=False), flush=True)

# 敏感性网格（解析期望：无信号=POOL_RATE 恒定，M1=解析份额）
grid = {}
for K in (6, 12, 20):
    for lam in (0, 0.1, 0.3):
        s = share_m1(K, lam)
        row = {}
        for p in (0.008, 0.013, 0.02):
            tot = VISITORS * p * GIFT
            row[f"p={p}"] = {"usd_m1": round(tot * s, 1), "usd_ns": round(tot * POOL_RATE, 1),
                             "uplift": round(s / POOL_RATE, 3)}
        grid[f"K={K},lambda={lam}"] = {"m1_share": round(s, 4), **row}
results["sensitivity_grid"] = grid
print("uplift range:", round(min(v["m1_share"] for v in grid.values()) / POOL_RATE, 2), "-",
      round(max(v["m1_share"] for v in grid.values()) / POOL_RATE, 2), flush=True)

# 图 1：中心情景对比柱状图
fig, ax = plt.subplots(figsize=(7, 4.2))
vals = [exp_total * POOL_RATE, exp_total * s_m1]
cis = [[central["usd_to_longwait_nosignal"]["ci95"][0] and exp_total * POOL_RATE - float(np.percentile(usd_ns, 2.5)),
        float(np.percentile(usd_ns, 97.5)) - exp_total * POOL_RATE],
       [exp_total * s_m1 - float(np.percentile(usd_m1, 2.5)),
        float(np.percentile(usd_m1, 97.5)) - exp_total * s_m1]]
bars = ax.bar(["No urgency signal\n(random feed)", "PawSponsor M1 ranking"], vals,
              color=["#B9C0C8", "#EA580C"], yerr=np.array(cis).T, capsize=5,
              error_kw={"ecolor": "#5B3A29"})
ax.set_ylabel("USD to long-wait pets / 1,000 visitors")
ax.set_title(f"Simulated donations to long-wait pets (center: K=12, λ=0.1, p=1.3%)\n"
             f"uplift ×{central['uplift_ratio']}, 95% MC interval, n={N_SIM} draws", fontsize=10)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 6, f"${v:.0f}", ha="center", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "policy_comparison.png", dpi=150)

# 图 2：uplift 对 λ（3 条 K 曲线）
fig, ax = plt.subplots(figsize=(7, 4.2))
for K, c in zip((6, 12, 20), ("#94A3B8", "#F59E0B", "#EA580C")):
    xs, ys = [], []
    for lam in (0, 0.1, 0.3):
        xs.append(lam)
        ys.append(grid[f"K={K},lambda={lam}"]["m1_share"] / POOL_RATE)
    ax.plot(xs, ys, "o-", color=c, label=f"top-{K} visible")
ax.axhline(1.0, color="#666", ls="--", lw=1)
ax.text(0.01, 1.01, "parity (no effect)", fontsize=9, color="#666")
ax.set_xlabel("attention decay λ")
ax.set_ylabel("uplift × (share vs pool rate)")
ax.set_title("Sensitivity: uplift of M1 ranking over no-signal feed", fontsize=11)
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "uplift_sensitivity.png", dpi=150)

results["honesty_notes"] = [
    "synthetic funnel; parameters from published benchmarks (M+R 2025), not a real A/B test",
    "attention model assumed (exponential decay); lambda sensitivity scanned",
    "OOF scores (GroupKFold by rescuer, seed 42) avoid in-sample optimism",
    "no causal claim: bounded what-if under stated parameters",
    "stakes citation: SPCA Selangor Annual Review 2018 - 847 intakes, 517 rehomed; review states thousands of strays face euthanasia",
]
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved results.json + 2 figs", flush=True)
