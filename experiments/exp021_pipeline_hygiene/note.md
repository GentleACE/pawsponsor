# exp021: Pipeline hygiene — permutation null check + counterfactual photo uplift

**预注册时间：2026-12-30，先于任何结果。** 本实验是外审启发（TwinPaw 的 permutation null、ravibatchu 的反事实叙事）的吸收落地，协议由本项目独立制定。

## Part A — Permutation null check（M1, 154 维）

**目的**：证明 M1 流水线在"无信号输入"下产出随机水平——pipeline 本身不带隐性泄漏。

**协议**：
1. 特征与 exp018 完全同构：Xtab 24（features_cache）+ fold-internal TF-IDF→SVD64 + photo_pred/has_img（fp16 logits @ ridge）+ fold-internal PCA64 = 154 维。
2. 保持 X 与 GroupKFold(5, RescuerID) 切分不动，仅将 y 随机置换（2 个独立 seed：43、44），LGBM 同配置（400 树/31 叶/lr 0.05）重训并出 OOF。
3. 判据（预注册）：
   - 每 seed 的 OOF AUC ∈ [0.45, 0.55]
   - 每 seed 的 P@100 ∈ [0.40, 0.60]（top-100 二项抽样波动 ±0.05，放宽到 0.1）
   - 任一 seed 越界 → 判定 pipeline 存在隐性泄漏，全部结论冻结排查。
4. 对照组：真 y 同配置 OOF（exp018 口径 P@100 ≈ 0.91）。null 与对照的差值即为"信号占比"。

**预期**：两 seed 均落区间。此检查是**通过性测试**，不产出性能数字。

## Part B — Counterfactual photo uplift（24 维 tabular+sent 模型）

**目的**：给 Photo Boost 建议一个可传播的量化叙事（学 ravibatchu 句式，不抄实现）。

**协议**：
1. 24 维（tabular18+sent6）GroupKFold(5) OOF 模型，photoamt 是其中的 tabular 特征。
2. 对每只宠物构造反事实向量：photoamt 1→4（其余 23 列不变），重打分。
3. 主结果：
   - mean predicted speed（0-4，小=快）：实际 vs 反事实
   - predicted long-wait share（pred ≥ 3 的占比）：实际 vs 反事实，Δpp
   - 反方向对照 photoamt 4→1：确认单调性（照片更少 → 预测等待更长）
4. **口径声明（必须随数字出现）**：observational counterfactual —— 反映的是模型学到的**关联**（photoamt 与领养速度的相关，可能被救助者用心程度等混杂因素驱动），**不是**"补拍 3 张照片"的因果干预效应。产品叙事中仅作 motivation 使用。

**预期**：单调（photoamt ↑ → 预测等待 ↓），方向性显著但幅度适中（若幅度大得可疑，反而要怀疑 photoamt 吸收了混杂）。

## 产出

- `results.json`：part_a（2 seeds × {auc, p_at_100, pass}）+ part_b（counterfactual 三组数字）
- 结论写入 W8 Writeup 素材库；Part A 同时进 evidence notebook v2。

---

## 结果与讨论（2026-12-30 实跑后追加）

### Part A — PASS ✅

- control（真 y）：P@100=0.87, AUC=0.6987, Spearman=0.41
- null seed 43/44：AUC 0.5088 / 0.5125，P@100 0.55 / 0.56，Spearman 0.0205 / 0.0152 —— 全部落回随机水平，双 seed 通过。Spearman 从 0.41 崩到 0.02 是最干净的"pipeline 无目标泄漏"证据。

### Part B — 违反预期 ❌（诚实记录，不硬凑叙事）

预注册预期是"单调（photoamt ↑ → 预测等待 ↓）"。实际：

- 全库 1→4：均值 speed 2.508→2.477（净降 0.031），但个体层面 **49.6% 预测变慢、37.8% 变快、12.7% 不变**
- 低照片子集（photoamt≤1，n=3416）：26.3%→18.5% 的 long-wait share 改善全部由 26.5% 的样本贡献（它们平均降 0.5），**73.5% 的样本预测反而变慢**
- 反向 4→1：51% 的宠物预测**变快** —— 完全违背单调假设
- 原始边缘相关 photoamt~speed = -0.023（弱正向，bin 均值 2.651→2.449 单调）

**判定：photoamt 的模型条件效应非单调、交互主导（边缘相关与条件效应方向分裂，混杂/快照伪影）**。机制猜测：PhotoAmt 是帖子滞留时间的"果"（挂越久补拍越多）而非"因"，同时与发帖新旧的快照效应纠缠。

**决策**：
1. **放弃 photo-count 反事实叙事**（本实验的原始动机之一）。不进 notebook，不进 Writeup 主张。
2. Part B 作为**负面控制发现**保留在 results.json —— 它同时构成对竞品同类叙事（"photo count 1→4 reduces underdog risk"）的方法论质疑：在同数据、同特征上做这类主张，需要先证明条件效应单调。
3. 产品的 "📷 Needs Photo Boost" 提示基于 M2 照片**质量**分数（内容层面：暗/糊/构图），因果链条独立于 photoamt **数量**，不受本发现影响。
