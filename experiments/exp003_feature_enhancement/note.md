# exp003 · 特征增强 + GroupKFold 协议修正

## 协议（预注册，先于结果固定）

- 协议修正动机：RescuerID 泄漏——随机 StratifiedKFold 会把同一救助者的宠物同时放进训练/验证，
  而真实部署面对的是新救助者的新宠物。5,595 个救助者，随机分折 kappa 虚高。
- 划分：GroupKFold(k=5)，group=RescuerID
- 配置A（对照）：exp001 基座 18 特征
- 配置B（增强）：基座 + sent_score/magnitude/max/min/n_sents/std + has_desc + desc_len_log
  + meta_lum_mean/lum_std/label_div/n_files
- 模型：LightGBM multiclass（n=600, lr=0.05, leaves=63, 其余同 exp001）
- 主指标：OOF kappa(QW)；通过标准 B≥0.36
- 特征缓存：enhanced 特征落盘 features_cache.csv 供 exp004/005 复用

## 结果（脚本自动填入）

- 配置A（基座，GroupKFold）: kappa(QW)=0.2445 / macroF1=0.2683 / acc=0.3452
- 配置B（增强，GroupKFold）: kappa(QW)=0.2672 / macroF1=0.2769 / acc=0.3593
- 增强收益 Δkappa: +0.0227
- 通过标准 B≥0.36: 未达标
- 总耗时: 643s
