# exp002 · Pawpularity 元数据基线

## 协议（预注册，先于结果固定）

- 假设：12 个构图 flag 已携带可观分数信号，纯元数据即可建立有竞争力的基线
- 特征：Subject Focus / Eyes / Face / Near / Action / Accessory / Group / Collage / Human / Occlusion / Info / Blur
- 划分：KFold(k=5, seed=42)，全量 9,912 行
- 模型：RidgeCV + LightGBM 回归，取 OOF RMSE 较优者报告
- 主指标：OOF RMSE（原赛官方指标）；辅指标 MAE
- 通过标准：RMSE ≤ 22（接近原赛元数据经验水平）；CNN 目标（W4）= 显著低于此基线
- 限制：不含像素信息；分数为页面浏览量派生，用作筹款排序信号存在域偏移（writeup 中披露）

## 结果（脚本自动填入）

- OOF RMSE: ridge=20.591 / lgb=20.683（最优 ridge）
- OOF MAE: ridge=15.421 / lgb=15.495
- 均值预测朴素基线 RMSE: 20.591
- 结论: ridge 被选为 W4 CNN 的对照基线；CNN 通过标准 = OOF RMSE 显著低于 20.591
