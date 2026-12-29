# PRD v1.0 — PawSponsor（代号）

> PetFinder.my - AI Fur Good · 单人参赛 · 2026-12-29 定稿 · 截止 2027-02-28

## 一句话

面向 PetFinder.my 生态的 AI 赞助引擎：把"该帮谁、怎么帮、帮了什么"翻译成可点击的具体筹款动作，让日常浏览宠物的时刻转化为稳定小额捐赠。

## 产品形态与范围

- **形态**：独立网页（静态站 + 浏览器端推理），可视为 PetFinder.my 的可集成组件演示
- **MVP 三屏**（宁少勿糙）：
  1. **宠物列表**：按 ML 紧迫度排序（triage 分 + 照片分徽章），顶置"最需要帮助"的宠物
  2. **宠物详情**：具体费用项（$30 = 一次疫苗 / $15 = 一周口粮 / $80 = 绝育手术）+ 模拟支付
  3. **赞助成功**：确认页 + 可分享卡片（回流入口）
- **明确不做**：用户偏好学习、个性化推荐模型、LLM API、真实支付、实物物流

## ML 位置（每个组件与 Notebook 一一对应）

| 组件 | 深度 | 数据 | 验证 | 部署 |
|---|---|---|---|---|
| M1 紧迫度 triage | **深做** | Adoption Prediction 14,993 条 | 预注册协议 → 5 折 OOF → 二次加权 kappa + 误差分析 | ONNX 浏览器端 |
| M2 照片分 | **深做** | Pawpularity 9,912 张 + 12 flag | OOF RMSE，超越 flags-only 基线 | 量化 ONNX / WebGPU |
| 冷启动推荐 | 规则 | — | 合成日志回放（诚实标注） | M1 排序 + M2 徽章 |
| bot 过滤 | 规则 | 合成流量 | 异常规则 AUC + 假阳性分析 | 频控 + 设备指纹 |

**域偏移风控**：照片分只作展示排序的次级信号，不作筹款额预测器；writeup 写明假设与局限。

## Impact 链路（Impact 30 分主战场）

浏览（新输入实测）→ 共情（具体费用项具象化捐赠理由）→ 支付（sandbox/mock）→ 更新与分享（回流拉新闭环）。用合成交易日志回放演示转化漏斗，并在 writeup 引用 nonprofit donor benchmarks 估每千用户预期筹款。

## 成本假设（Cost 10 分 + Budget 奖弹药）

- 静态托管（Cloudflare Pages / Vercel 免费层）+ 推理全部浏览器端 → 服务端推理成本 $0
- 每千月活用户成本目标 **<$5/月**（域名摊销在内），W6 用真实测量数据替换估算
- 预期筹款 ≥ 成本 20 倍（以转化率 2% × 客单 $5 为保守基准，写明引用）

## 红线

1. 严禁抓取/请求真实 PetFinder.my 站点与生产端点（DQ）
2. attach 到 writeup 的 Notebook 截止后自动公开 → 不得含任何密钥
3. 评委凭证（如有）放私人 Notebook，仅分享给 andykoh 与 martynaplomecka
4. 支付一律 sandbox/mock，不产生真实扣款
5. 文档与报告中不添加水印

## 命中奖项

主赛道（$20k/$10k/$5k）+ Budget Deployment（近零推理成本）+ Community Engagement（分享回流 + bot 过滤），一套系统覆盖。

## 排期（9 周 × 10–12h）

W1 数据+EDA+双基线+PRD → W2–3 triage 深做（复核门 1）→ W4 Pawpularity CNN+ONNX → W5 三屏 MVP → W6 集成+成本实测（复核门 2）→ W7 视频 → W8 Writeup+提交 → W9 缓冲保在线。
