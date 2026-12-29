# W1 EDA 报告 — 双数据集探索与双基线

> PetFinder.my - AI Fur Good · 2026-12-29 · 环境：RTX 5060 Laptop 8GB / Python 3.13
> 数据：官方 starter（AI Fur Good 比赛自带打包），未触碰 PetFinder.my 实时站点

## 1. 数据概览

| 数据集 | 位置 | 规模 | 内容 |
|---|---|---|---|
| Adoption Prediction | `data/petfinder-adoption-prediction/` | train 14,993 × 24 | 表格属性 + 描述文本 + 58,311 张图片 + sentiment/metadata JSON |
| Pawpularity | `data/petfinder-pawpularity-score/` | train 9,912 × 14 | 图片 + 12 个构图 flag + 分数（1–100） |

## 2. Adoption Prediction 关键发现

**标签分布（AdoptionSpeed 0=最快 … 4=未领养）**：

| 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 410 (2.7%) | 3,090 (20.6%) | 4,037 (26.9%) | 3,259 (21.7%) | 4,197 (28.0%) |

- 类别不均衡：4 类占 28%——triage 排序场景下可用"速度低于阈值"的二值化辅助评估
- **照片数是最强信号之一**：PhotoAmt 均值 3.89，且与领养速度单调相关（见图）
- **描述长度是表格特征里重要性第一**（exp001 split 63k vs 第二名 age 26k）——而 sentiment JSON 覆盖率 96.3%，说明 W2–W3 把情感分数/句法特征喂进模型空间很大
- 反直觉关联：未接种疫苗（2.36）比已接种（2.67）"更快被领养"。这是相关性不是因果（可能是救助者习惯与救助渠道混杂）——**writeup 误差分析素材，避免因果表述**
- 每只宠物平均 3.9 张图，97.7% 有图；97.7% 有元数据 JSON（Google Cloud Vision 标签可用）

![adoption overview](figures/adoption_overview.png)

## 3. Pawpularity 关键发现

- 分数：均值 38.0，标准差 20.6，范围 1–100
- **12 个 flag 与分数的相关系数全部 ≈ 0**（最大 |corr| = 0.024，Blur）——元数据几乎不携带分数信息
- 组间均值差有描述意义但不构成因果：Blur(−1.89)、Subject Focus(−1.24)、Accessory(+1.09)、Group(+1.01)
- 图片抽检 100 张：均值 892×804，最小 217px，最大 1280px

![pawpularity overview](figures/pawpularity_overview.png)
![pawpularity flag corr](figures/pawpularity_flag_corr.png)

**对方案的直接修正**：原设想"12 flag → 可解释改进建议"的因果链不成立。调整为——照片**分数**由 W4 的 CNN 像素模型给出（作为排序次级信号）；12 flag 转为**描述性构图清单**（"照片模糊/缺眼神接触"提示救助者，诚实标注为描述性指引而非分数承诺）。

## 4. 双基线结果（预注册协议见 experiments/*/note.md）

### exp001 · triage 基线（LightGBM，纯表格，5 折 OOF）

| 指标 | 值 | 参照 |
|---|---|---|
| **二次加权 kappa（主指标）** | **0.3203** | 多数类 acc = 0.2799 |
| macro-F1 / acc | 0.3354 / 0.3997 | — |

- Top 特征：desc_len、age_log、photoamt、breed1、state——符合常识
- 原赛参照：纯表格方案 kappa ≈ 0.36–0.40；全场赢家（含图片+文本）≈ 0.46–0.47。0.32 为**偏保守起点**（未含任何文本/图片特征），W2–W3 增强空间明确

![confusion](../experiments/exp001_triage_baseline/confusion_matrix.png)

### exp002 · Pawpularity 元数据基线（12 flag → 分数，5 折 OOF）

| 模型 | OOF RMSE | OOF MAE |
|---|---|---|
| Ridge（最优） | **20.591** | 15.421 |
| LightGBM | 20.683 | 15.495 |
| 均值朴素预测 | 20.591 | — |

- **元数据基线 = 朴素均值**：12 flag 提供的预测力为零（与 §3 相关性发现互相印证）
- 这正是原赛公认格局：flags-only ≈ naive，CNN 像素模型头部 ≈ 17.2–17.6
- **W4 CNN 通过标准：OOF RMSE 显著低于 20.591，目标 ≤ 18.5**；排序用途（次级信号）下 18–19 已够用

![pred scatter](../experiments/exp002_pawpularity_meta_baseline/pred_scatter.png)

## 5. 对 W2–W4 的输入

1. **triage 增强（W2–3）**：情感 score/magnitude（96.3% 覆盖）+ 描述长度分桶 + metadata 标签聚合；考虑序数回归利用 0–4 结构；误差分析重点看 3↔4 混淆
2. **照片分（W4）**：EffNet-B0 级小 CNN，384px 输入，RTX 5060 上单折训练约 20–40 分钟可行；导出量化 ONNX 浏览器端推理
3. **成本实测（W6）**：浏览器端 ONNX 路线不受本节结果影响，维持
4. 诚实性检查表：flags 建议改描述性清单 ✓；Vaccinated 关联避免因果表述 ✓；照片分仅次级排序信号 ✓
