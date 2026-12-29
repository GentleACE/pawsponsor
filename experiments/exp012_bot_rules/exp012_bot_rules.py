"""exp012: bot 规则组件 — 合成流量演示（诚实标注：合成数据，规则非 ML）

协议（先于结果固定）：
- 合成流量：1,000 个正常捐赠会话 + 30 个 bot 会话（分属 5 个设备指纹簇，
  每个 bot 会话 30 笔高频支付）。
  正常会话：浏览 3-12 页，会话时长 2-30 分钟，1-2 笔支付，金额 ∈ {15,30,80}。
  bot 会话：浏览 0-1 页，时长 < 3 分钟，30 笔支付，金额高熵随机 {5..100}。
- 规则引擎（三条，与 MVP 页面频控演示同源）：
  R1 频控：60 秒滑动窗口内 >5 笔支付 → 拦截
  R2 行为：会话浏览页数 < 3 且支付数 >= 5 → 拦截
  R3 指纹：同设备指纹 24h 内聚合支付 > 20 笔 → 拦截该指纹下全部后续会话
- 指标：bot 检出率（recall）、正常会话误伤率（FPR）、精确率。
  预注册合格线：recall >= 0.9 且 FPR <= 0.01（1000 正常误伤 <= 10）。
- 边界声明：规则组件为演示性防御（社区奖卖点），不承担生产级反欺诈主张。
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp012_bot_rules"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(42)

N_NORMAL, N_BOT, BOT_PAYMENTS = 1000, 30, 30

# ---------- 合成会话 ----------
sessions = []  # {sid, kind, fingerprint, browses, duration_min, pays:[{t_offset_s, amount}]}
for i in range(N_NORMAL):
    browses = int(rng.randint(3, 13))
    dur = float(rng.uniform(2, 30))
    n_pay = int(rng.randint(1, 3))
    pays = sorted(rng.uniform(60, dur * 60, n_pay).tolist())
    sessions.append({"sid": f"n{i}", "kind": "normal", "fp": f"dev{rng.randint(0, 800):03d}",
                     "browses": browses, "duration_min": dur,
                     "pays": [{"t": round(t), "amt": int(rng.choice([15, 30, 80]))} for t in pays]})
bot_fps = [f"botfp{k}" for k in range(5)]
for i in range(N_BOT):
    pays = sorted(rng.uniform(5, 170, BOT_PAYMENTS).tolist())  # <3 分钟内 30 笔
    sessions.append({"sid": f"b{i}", "kind": "bot", "fp": bot_fps[i % 5],
                     "browses": int(rng.randint(0, 2)),
                     "duration_min": float(rng.uniform(0.5, 3)),
                     "pays": [{"t": round(t), "amt": int(rng.randint(5, 101))} for t in pays]})

# ---------- 规则引擎（预注册阈值） ----------
R1_WINDOW, R1_LIMIT = 60, 5
R2_MIN_BROWSE, R2_MIN_PAYS = 3, 5
R3_FP_LIMIT, R3_WINDOW_H = 20, 24

flags, blocked = {}, set()
for s in sessions:
    ts = [p["t"] for p in s["pays"]]
    hit = []
    # R1
    for j, t in enumerate(ts):
        if sum(1 for u in ts if t <= u < t + R1_WINDOW) > R1_LIMIT:
            hit.append("R1"); break
    # R2
    if s["browses"] < R2_MIN_BROWSE and len(ts) >= R2_MIN_PAYS:
        hit.append("R2")
    flags[s["sid"]] = hit

# R3（指纹聚合，二次扫描）
fp_counts = {}
for s in sessions:
    fp_counts.setdefault(s["fp"], 0)
    fp_counts[s["fp"]] += len(s["pays"])
r3_fps = {fp for fp, c in fp_counts.items() if c > R3_FP_LIMIT}
for s in sessions:
    if s["fp"] in r3_fps:
        flags[s["sid"]].append("R3")

for s in sessions:
    if flags[s["sid"]]:
        blocked.add(s["sid"])

# ---------- 指标 ----------
tp = sum(1 for s in sessions if s["kind"] == "bot" and s["sid"] in blocked)
fn = sum(1 for s in sessions if s["kind"] == "bot" and s["sid"] not in blocked)
fp = sum(1 for s in sessions if s["kind"] == "normal" and s["sid"] in blocked)
tn = sum(1 for s in sessions if s["kind"] == "normal" and s["sid"] not in blocked)
recall = tp / (tp + fn)
fpr = fp / (fp + tn)
precision = tp / max(tp + fp, 1)
rule_hit_dist = {r: sum(1 for h in flags.values() if r in h) for r in ("R1", "R2", "R3")}

results = {
    "protocol": {"n_normal": N_NORMAL, "n_bot": N_BOT, "bot_payments_each": BOT_PAYMENTS,
                 "rules": {"R1": f">{R1_LIMIT} pays in {R1_WINDOW}s",
                           "R2": f"browses<{R2_MIN_BROWSE} and pays>={R2_MIN_PAYS}",
                           "R3": f"same fingerprint >{R3_FP_LIMIT} pays/{R3_WINDOW_H}h"},
                 "pass_line": "recall>=0.9 and FPR<=0.01"},
    "confusion": {"tp_bot_blocked": tp, "fn_bot_missed": fn,
                  "fp_normal_blocked": fp, "tn_normal_passed": tn},
    "metrics": {"bot_recall": round(recall, 3), "normal_fpr": round(fpr, 4),
                "precision": round(precision, 3), "pass": bool(recall >= 0.9 and fpr <= 0.01)},
    "rule_hits": rule_hit_dist,
    "honest_boundary": "synthetic traffic; rule-based demo guard (community-engagement feature), not a production anti-fraud claim",
}
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- 图：规则命中与误伤可视化 ----------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].bar(["bot\n(n=30)", "normal\n(n=1000)"],
          [tp / 30 * 100, fp / 1000 * 100], color=["#e76f51", "#4C78A8"])
ax[0].set_ylabel("% blocked"); ax[0].set_ylim(0, 105)
ax[0].set_title("Block rate by session kind")
for i, v in enumerate([tp / 30 * 100, fp / 1000 * 100]):
    ax[0].text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=10)
ax[1].bar(list(rule_hit_dist), list(rule_hit_dist.values()), color="#4C78A8")
ax[1].set_title("Rule hits (sessions)"); ax[1].set_ylabel("sessions flagged")
for i, (k, v) in enumerate(rule_hit_dist.items()):
    ax[1].text(i, v + 0.5, str(v), ha="center", fontsize=10)
fig.suptitle("Bot guard demo — synthetic traffic (rules pre-registered)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "bot_guard.png", dpi=150)
print(json.dumps(results["metrics"], ensure_ascii=False), "| rule_hits:", rule_hit_dist)
