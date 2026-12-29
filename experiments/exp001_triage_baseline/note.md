# exp001 · 紧迫度 triage 基线

## 协议（预注册，先于结果固定）

- 假设：纯表格特征即可为筹款优先级排序提供有效信号（基线门槛）
- 特征：Type / Age(log) / Breed1(top30+other) / Gender / MaturitySize / FurLength /
  Vaccinated / Dewormed / Sterilized / Health / Quantity / Fee(log+has_fee) /
  State(top15+other) / PhotoAmt / desc_len / name_exists
- 划分：StratifiedKFold(k=5, seed=42)，全量 14,993 条训练
- 模型：LightGBM 多分类 (objective=multiclass, num_class=5)
- 主指标：OOF 二次加权 kappa（原赛官方指标）；辅指标 macro-F1、accuracy
- 通过标准：kappa 显著高于多数类基线（accuracy 之最高类占比）
- 限制：不含图片与文本语义特征（W2–W3 增强）；标签 0–4 为序数，多分类未利用序数结构

## 结果（脚本自动填入）

- OOF quadratic weighted kappa: **0.3203**
- OOF macro-F1 / accuracy: 0.3354 / 0.3997（多数类基线 acc=0.280）
- Top 特征: desc_len, age_log, photoamt, breed1, state, fee_log, quantity, gender
- 结论与下一步: 见 W2–W3 增强计划（情感特征、序数建模、图片特征）
