# exp006 · 特征族消融

## 协议（预注册）

8 个特征组合 × GroupKFold(5)，LGBM 同 exp003。选择规则：kappa 最高，
与更简配置差距 ≤0.01 时取特征更少者（ONNX 部署偏好小特征集）。

## 结果（脚本自动填入）

- base: kappa=0.2445 (18 feats)
- base+desc: kappa=0.2469 (20 feats)
- base+sent: kappa=0.2622 (24 feats)
- base+meta: kappa=0.2712 (22 feats)
- base+meta_nolum: kappa=0.2628 (20 feats)
- base+sent+desc: kappa=0.2638 (26 feats)
- base+sent+desc+meta_nolum: kappa=0.2675 (28 feats)
- full: kappa=0.2672 (30 feats)

- **胜者: base+meta_nolum**（特征已缓存 features_cache_best.csv）
- 总耗时: 134s
