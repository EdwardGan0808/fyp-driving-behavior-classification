# 验证记录 / Validation record

验证日期：2026-12-12。

## 中文

- 7 项自动检查通过：输入归一化与异常输入、训练／验证／测试互斥、组间隔离、类别约束、合成信号特征维度、历史汇总指标与混淆矩阵一致性。
- 基线与不平衡训练入口均使用纯随机合成数据完成 1 个 epoch 的冒烟测试。输入为 600 × 300，30 个合成分组，划分后训练／验证／测试分别为 360／120／120 行。
- 检查两种入口均只生成一个 `aggregate.json`，不写出输入、逐样本预测、分组信息或模型权重；合成数据及运行产物不进入版本控制。
- Python 源码语法与 Markdown 本地链接检查通过；两张重新绘制的汇总图已人工查看。
- 发布时通过精确文件清单、SHA-256、常见凭证与私人路径检查，并核对 Git 跟踪文件。

合成测试只验证流程可运行与输出范围，不能验证真实数据效果、模型收敛或泛化能力。原始数据未在此次整理中重新训练。

## 本次运行环境 / Tested environment

Python 3.12.14 on Windows; TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.5.3, scikit-learn 1.9.1, imbalanced-learn 0.14.2, Matplotlib 3.11.2.

依赖文件给出兼容范围；上表记录本次实际环境，不代表所有版本组合都经过测试。

## English

Seven automated checks passed, covering input validation, disjoint row/group partitions, label constraints, synthetic feature extraction and consistency of historical aggregate metrics. Both training variants completed a one-epoch smoke test on 600 entirely synthetic rows with 300 features and 30 synthetic groups (360/120/120 split).

Each run produced only one aggregate JSON output. Synthetic inputs and run outputs are excluded from Git. Source syntax, local documentation links and regenerated figure appearance were checked. The release audit verifies the exact file inventory, hashes, common credential/private-path patterns and tracked files.

These checks establish execution and output behavior only. They do not establish convergence or real-world performance, and no private-data retraining was performed.
