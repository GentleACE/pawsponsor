# -*- coding: utf-8 -*-
"""exp022: monotone constraint on photoamt — 修复反事实非单调？

口径与 exp021 Part B 严格一致（24 维 OOF, GroupKFold(5), LGBM 400 树）。
处理组 photoamt monotone=-1（照片多 -> 预测 speed 更小/更快领养）；对照组无约束（exp021 复算同 seed）。
判据见 note.md（预注册）。
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp022_monotone_photoamt"
OUT.mkdir(parents=True, exist_ok=True)

BASE = ["type", "age_log", "breed1", "gender", "maturity", "furlen", "vaccinated",
        "dewormed", "sterilized", "health", "quantity", "fee_log", "has_fee", "state",
        "photoamt", "videoamt", "desc_len", "name_exists"]
SENT = ["sent_score", "sent_magnitude", "sent_max_score", "sent_min_score",
        "sent_n_sents", "sent_score_std"]
COLS = BASE + SENT
PA_IDX = COLS.index("photoamt")

df = pd.read_csv(ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv")
Xtab = pd.read_csv(ROOT / "experiments" / "exp003_feature_enhancement" / "features_cache.csv",
                   index_col=0)[COLS]
y = df["AdoptionSpeed"].values.astype(float)
urgent = (y >= 3).astype(int)
groups = df["RescuerID"].values
assert len(Xtab) == len(df) == 14993

gkf = list(GroupKFold(n_splits=5).split(Xtab, y, groups=groups))
MONO = [-1 if i == PA_IDX else 0 for i in range(len(COLS))]   # photoamt 单调：↑ -> speed ↓

def run_oof(constrained, seed0=70):
    o = np.zeros(len(y))
    for fi, (tr, va) in enumerate(gkf):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                              min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                              monotone_constraints=(MONO if constrained else None),
                              random_state=seed0 + fi, verbose=-1)
        m.fit(Xtab.values[tr], y[tr])
        o[va] = m.predict(Xtab.values[va])
    idx = np.argsort(-o)[:100]
    return o, {"p_at_100": round(float(urgent[idx].mean()), 4),
               "auc": round(float(roc_auc_score(urgent, o)), 4),
               "spearman": round(float(spearmanr(o, y).statistic), 4)}

def counterfactual(o_orig_fn, seed0=70):
    """对每组 folds 训练原模型 + 反事实（photoamt 1->4 / 4->1），返回 OOF 三组预测。"""
    o_orig = np.zeros(len(y)); o_up = np.zeros(len(y)); o_dn = np.zeros(len(y))
    for fi, (tr, va) in enumerate(gkf):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                              min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
                              monotone_constraints=(MONO if o_orig_fn else None),
                              random_state=seed0 + fi, verbose=-1)
        m.fit(Xtab.values[tr], y[tr])
        base = Xtab.values[va]
        o_orig[va] = m.predict(base)
        up = base.copy(); up[:, PA_IDX] = 4.0
        dn = base.copy(); dn[:, PA_IDX] = 1.0
        o_up[va] = m.predict(up); o_dn[va] = m.predict(dn)
    return o_orig, o_up, o_dn

def cf_block(o_a, o_b, mask=None):
    """口径警示：全库覆盖方向混杂（photoamt>=4 的样本被 '1->4' 覆盖实为下降）。
    单调性判定必须用 mask 取纯方向子集：1->4 只看原值<4（纯增加），4->1 只看原值>1（纯减少）。"""
    if mask is None:
        d = o_a - o_b
        la, lb = (o_a >= 3).mean(), (o_b >= 3).mean()
    else:
        d = o_a[mask] - o_b[mask]
        la, lb = (o_a[mask] >= 3).mean(), (o_b[mask] >= 3).mean()
    return {"n": int(d.size),
            "delta_mean_speed": round(float(d.mean()), 4),
            "lw_share_a": round(float(la), 4),
            "lw_share_b": round(float(lb), 4),
            # d = o_a - o_b；d>0 => 覆盖后预测更小 => 更快。faster/slower 标签修正（exp021 曾写反）
            "pct_faster": round(float((d > 0).mean()), 4),
            "pct_slower": round(float((d < 0).mean()), 4)}

pa_vals = Xtab.values[:, PA_IDX]
INC = pa_vals < 4    # 1->4 为纯增加的子集（n≈9052）
DEC = pa_vals > 1    # 4->1 为纯减少的子集（n≈10060）

results = {}
t0 = time.time()
print("== unconstrained (exp021 replicate, seed 70-74) ==", flush=True)
o_u, mets_u = run_oof(False)
o_orig_u, o_up_u, o_dn_u = counterfactual(False)
results["unconstrained"] = {**mets_u,
    "cf_1to4_pure_increase": cf_block(o_orig_u, o_up_u, INC),
    "cf_4to1_pure_decrease": cf_block(o_orig_u, o_dn_u, DEC)}
print(f"  P@100={mets_u['p_at_100']} AUC={mets_u['auc']} | cf 1->4 (pure): faster {results['unconstrained']['cf_1to4_pure_increase']['pct_faster']}, slower {results['unconstrained']['cf_1to4_pure_increase']['pct_slower']}", flush=True)

print("== constrained (photoamt monotone=-1) ==", flush=True)
o_c, mets_c = run_oof(True)
o_orig_c, o_up_c, o_dn_c = counterfactual(True)
results["constrained"] = {**mets_c,
    "cf_1to4_pure_increase": cf_block(o_orig_c, o_up_c, INC),
    "cf_4to1_pure_decrease": cf_block(o_orig_c, o_dn_c, DEC)}
print(f"  P@100={mets_c['p_at_100']} AUC={mets_c['auc']} | cf 1->4 (pure): faster {results['constrained']['cf_1to4_pure_increase']['pct_faster']}, slower {results['constrained']['cf_1to4_pure_increase']['pct_slower']}", flush=True)

results["gates"] = {
    "monotonicity_hold": bool(results["constrained"]["cf_1to4_pure_increase"]["pct_slower"] == 0.0),
    "p100_cost": round(mets_u["p_at_100"] - mets_c["p_at_100"], 4),
    "p100_cost_ok": bool(mets_u["p_at_100"] - mets_c["p_at_100"] <= 0.02),
    "effect_gain_x": round(abs(results["constrained"]["cf_1to4_pure_increase"]["delta_mean_speed"]) /
                           max(abs(results["unconstrained"]["cf_1to4_pure_increase"]["delta_mean_speed"]), 1e-9), 2),
    "exp021_artifact_note": "exp021's '49.6% slower at 1->4' mixed in samples whose photoamt was >=4 (override = decrease); the clean monotonicity evidence is the pure-increase subset (pa<=1) only",
    "caveat": "monotone is an imposed prior; counterfactual remains associative, not causal",
}
print("gates:", json.dumps(results["gates"]), flush=True)
(OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("saved results.json |", f"{time.time()-t0:.0f}s", flush=True)
