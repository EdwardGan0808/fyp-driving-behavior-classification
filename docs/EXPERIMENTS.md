# 实验方法与证据审查 / Experiment audit

## 证据层级

- 最终报告用于确认研究主题、方法概述和报告指标，不发布原文、附图、学校／个人信息。
- 三个基线分类报告与混淆矩阵来自同一份历史训练日志；改进版来自另一份汇总日志。
- `aggregate_metrics.json` 只保留这些日志中的分类汇总及计数，`summary.csv` 是其简表。没有记录对应关系、真实样本内容或个体标识。
- 数值结构由提取脚本读取分类报告，图表由发布 JSON 重新生成；未复制日志原件或图像元数据。

## 方法与超参数（源代码快照）

| 配置 | 基线 | 不平衡版本 |
|---|---|---|
| 输入维数 / 输出类别 | 300 / 3 | 300 / 3 |
| 隐藏层 | 512, 256, 128 | 704, 368, 160 |
| Dropout | 0.4 | 0.38 |
| L2 | 1e-4 | 8e-5 |
| Adam 学习率 | 0.0005 | 0.00022 |
| 梯度裁剪 | clipnorm=1.0 | clipnorm=1.0 |
| 损失 | 分类交叉熵 | Focal Loss，gamma=2，alpha=[0.2, 0.5, 0.45] |
| 过采样 | RandomOverSampler | SMOTE，类别 1/2 目标为类别 0 的 60% |
| 原脚本 batch / epochs | 1024 / 100 | 512 / 130 |

以代码执行值为准：原注释与打印文字中还存在不同的层宽、gamma、alpha 和采样比例。代码中的特征放大系数为 1.15，而提示文字也不一致。训练日志／权重版本缺少可靠关联，不声称这些超参数必然生成每一项历史结果。当前仓库只保留模型定义，不发布权重。

## 影响结论的发现

1. **评估集复用：** 原流程先 80/20 分层划分，再将后一部分同时用作 EarlyStopping／学习率调节的验证集和最终评估集。它不是完全独立测试集。
2. **真实标签进入特征：** 原改进版本在划分前，按照真实类别选择样本并放大部分特征。这种依赖未知真实标签的预处理无法在真实预测时直接执行，且污染评估解释。整理版移除该步骤。
3. **阈值口径不同：** 改进版本先用 argmax 进行 `evaluate()`，再用类别 2 概率 >0.33 的规则调整预测并生成报告。84.21% 与 84.20% 因此不应混为同一指标。
4. **没有干净消融：** 网络容量、损失、采样、输入变换和阈值同时变化，不能据此把 F1 提升归因于某一个因素。不同损失函数的 loss 数值也不可直接比较优劣。
5. **独立性待验证：** 未从归档材料确认按采集对象或会话划分。相邻片段可能相关，行级随机划分不代表跨对象泛化。
6. **没有置信区间：** 现有记录不足以形成多种子统计置信结论。类别 1 的 F1 在改进后仍仅为 0.3127，不能表述为所有类别均已达到高可靠性。

## 修正后的参考实现

`src/train.py` 按约 60/20/20 划分训练／验证／测试，组划分时实际样本比例取决于组大小。早停只读取验证集，模型选择完成后才预测测试集。仅训练集过采样，去掉真实标签特征放大，不做测试集阈值调整。输入仍采用逐行归一化，不拟合跨样本缩放统计。

为便于审阅，本入口使用统一的验证 loss 监控，并不逐项模仿历史回调。任何阈值或超参数调整应在训练／验证阶段完成。组信息可选，但缺失时必须标注仅为行级划分。

## English

Historical logs and the final report support the recorded aggregate table, not an independent generalization claim. Source comments differ from executable hyperparameters, and there is no reliable mapping between every saved weight and run configuration. The legacy pipeline reused evaluation data for validation callbacks, used true-label-dependent feature enhancement in the imbalance experiment, and applied a post-evaluation threshold override. These issues prevent a clean causal interpretation of the reported gain.

The reference CLI fixes partition separation and removes target-dependent preprocessing and test-time threshold adjustment. It is a revised protocol, not a verified reproduction of the archived results. Further work requires authorized private data, group-disjoint splits where appropriate, ablations and repeated runs. No new private-data benchmark was executed during this release.
