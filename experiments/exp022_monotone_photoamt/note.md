# exp022: monotone constraint — can it fix the photoamt counterfactual?

**预注册：2027-01-02，先于结果。** 偷师对象：未来鸟@ FurFund Studio 的 Monotone LightGBM。动机：exp021 发现 photoamt 条件效应非单调（1→4 后 49.6% 预测更慢），若给 photoamt 施加单调约束（照片多 → 预测等待更短，monotone=+1 对 speed 而言是 −1 方向）：

## 协议

1. 口径与 exp021 Part B 严格一致：24 维（tabular18+sent6），GroupKFold(5) by RescuerID，LGBM 400 树/31 叶/lr 0.05，seed 70–74。
2. 处理组：`monotone_constraints` 中 photoamt 列 = -1（photoamt ↑ → AdoptionSpeed 预测值 ↓，即更快被领养）。
3. 对照组：无约束（exp021 复算，同 seed）。
4. 两组各测：
   - OOF 性能：P@100 / AUC / Spearman（真 y）
   - 反事实：photoamt 1→4 与 4→1 全库重打分，Δ_mean_speed、lw_share 变化、单调性判定
5. 判据（预注册）：
   - **单调性**：约束组 1→4 后变慢的宠物比例应为 0%（数学保证）——若 >0 说明约束未生效（bug）
   - **性能代价**：约束组 P@100 相对无约束 drop ≤ 0.02 视为可接受；> 0.02 视为"约束代价过高"
   - **效应量**：约束组 1→4 的平均 Δ_speed 应明显大于无约束组的 -0.031（否则约束只带来形式单调、无实质叙事）
6. **口径不变**：即使单调性修复，monotone 是强加先验——反事实仍为关联叙事，非因果；结论只改变"叙事是否自洽"，不升级为因果主张。

## 预期

- 性能小幅下降（photoamt 是弱特征，约束代价小）
- 反事实变单调、效应量增大 → "photo count 叙事在受约束模型下自洽"可进 Writeup（标注 monotone-prior 口径）

---

## 结果与讨论（2027-01-02 实跑后追加）

**过程中抓到 exp021 的标签 bug**（pct_faster/pct_slower 写反，详见 exp021 note.md 更正声明）——本实验的第一轮跑分"约束组 46% slower、单调性失效"其实是约束**正常生效**+覆盖方向混杂（photoamt≥4 样本被 1→4 覆盖实为下降）+标签反转三重叠加。修正口径（纯方向子集）与标签后重跑：

| 组 | 纯增加子集（pa<4，n≈9052）1→4 | P@100 | AUC |
|---|---|---|---|
| 无约束 | faster **61.4%** / slower 38.4% | 0.84 | 0.6748 |
| monotone=-1 | **faster 82.1% / slower 0.0%** | **0.85** | 0.6726 |

**结论**：

1. **单调约束完全生效**（数学保证兑现：0% 违反），且 **P@100 无代价**（甚至 +0.01）、AUC 仅 −0.002。
2. 无约束模型确有 **38.4% 非单调反向**——exp021 的"非单调成分"真实存在但温和（修正前声称"大多数反向"是标签 bug）。
3. 效应量 ×1.67（约束收紧了 photoamt 的响应通道，其他特征不再吸收其方差）。
4. 4→1 纯减少子集对称验证：约束组 0% faster（全部变慢或不变）✓。

**写入 Writeup 的叙事**（monotone-prior 口径）：

> "On a monotone-constrained model (photo count ↑ ⇒ predicted wait ↓, enforced), moving a listing from 1 to 4 photos lowers the predicted long-wait share from 26.3% to 18.5% (−7.7pp) for pets with ≤1 photo — the quantified motivation behind the demo's Photo Boost hints. The constraint is a stated prior, not a causal claim."

**对 evidence notebook 的含义**：v2（排队中）不含 counterfactual cell；v3 增量可加回 monotone 口径的 cf cell（约束模型 + 纯方向子集数字 + 先验声明）。待 v2 全量结果后一并决定。
