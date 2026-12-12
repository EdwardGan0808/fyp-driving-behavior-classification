# 驾驶行为识别与不平衡学习 | Driving Behavior Classification

[中文](#zh-cn) · [English](#en)

<a id="zh-cn"></a>
## 中文

基于传感器时序信号的毕业设计，研究加速、制动与转弯行为的三分类问题。工作涵盖信号特征构建、DNN 基线、类别不平衡处理和统计评估；本仓库是重新整理的**无原始数据展示版**，用于介绍方法、实现与已记录实验。

**技术栈：** Python、NumPy、scikit-learn、TensorFlow/Keras、imbalanced-learn、Matplotlib。

### 系统与方法

```mermaid
flowchart LR
    A[私有采集与标注系统] --> B[私有时序片段]
    B --> C[极值几何 / 分段线性 / 积分特征]
    C --> D[300维特征与样本内归一化]
    D --> E[DNN分类与不平衡学习]
    E --> F[仅导出汇总指标与统计图]
```

- **特征工程：** 从局部极值几何、分段线性拟合和积分量三个角度描述信号，形成固定长度模型输入。相关纯计算函数保留，原始数据读入与来源映射不公开。
- **基线模型：** 512→256→128 隐藏层，配合 Batch Normalization、Dropout、L2 正则和交叉熵；训练集随机过采样。
- **不平衡实验：** 转弯任务探索 Focal Loss、SMOTE、类别权重与更大网络，重点观察宏平均 F1 和各匿名类别的表现。
- **完整项目背景：** 最终报告还描述了 PCB、3D 打印外壳及云端采集／标注平台。这些部分仅作架构概述；本仓库不包含硬件设计文件、数据库、平台部署文件或完整集成演示，不据此声称已发布完整系统。

### 历史实验结果

| 任务／版本 | 分类报告准确率 | Macro F1 | Weighted F1 | 评估样本总数 |
|---|---:|---:|---:|---:|
| 加速基线 | 97.19% | 0.9384 | 0.9730 | 17,279 |
| 制动基线 | 96.14% | 0.8600 | 0.9626 | 20,321 |
| 转弯基线 | 84.46% | 0.5124 | 0.8821 | 40,191 |
| 转弯改进实验 | 84.20% | 0.7244 | 0.8833 | 40,191 |

![历史汇总指标](results/figures/metrics.png)

**重要边界：这些是历史日志中的汇总记录，不是独立测试集上的已验证泛化成绩。** 原代码将评估集同时用于训练回调；改进版还依据真实标签修改划分前的特征。因而不能将 Macro F1 的变化单独归因于 Focal Loss 或 SMOTE。数据风险、代码／日志差异及评估协议见[实验审查](docs/EXPERIMENTS.md)。

转弯改进实验的模型 `evaluate()` 记录为 84.21%，随后调整决策阈值的分类报告为 84.20%；上表使用后者，与报告中的 F1 对齐。类别统一使用 `class_0/1/2`，不提供样本对应关系或来源。

![匿名类别混淆矩阵](results/figures/confusion_matrices.png)

### 本次整理与修改

1. 只从源文件中提取无数据的特征函数和模型结构，去掉私人路径、文件名映射及数据加载逻辑。
2. 新训练入口使用训练／验证／测试三部分；可传入本地分组信息实现组间隔离，仅在训练集上过采样。
3. 移除依据真实标签修改输入的步骤，默认以 argmax 预测；不在测试集上调整阈值。
4. 运行结果只写汇总指标，不导出样本、逐条预测、组标识或权重；新的本地运行目录不进入 Git。

修正协议尚未在原始数据上重新训练，**历史结果不能代表新入口的效果**。网络结构来自代码快照，不能仅凭日志确定每个历史模型的准确版本。

### 使用方式

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/plot_results.py
python scripts/audit_release.py
```

已通过 7 项自动检查和两种模型的合成数据训练测试，详见[验证记录](docs/VALIDATION.md)。以上检查与绘图无需私有数据。若要用自己获授权的数据进行训练，先安装 `requirements-training.txt`，按[本地输入接口](docs/LOCAL_INPUT.md)准备仓库外的 NPZ：

```bash
python -m pip install -r requirements-training.txt
python src/train.py --input /private/path/input.npz --variant baseline --output runs/baseline
python src/train.py --input /private/path/input.npz --variant balanced --epochs 130 --output runs/balanced
```

示例路径不是项目真实路径。输入数据和生成结果均不得直接提交。无分组信息时，入口只能进行行级分层划分，不能证明跨采集会话／跨对象泛化。

### 仓库内容与隐私

| 目录 | 内容 |
|---|---|
| `src/` | 无数据特征函数、模型定义与修正后的训练入口 |
| `results/` | 历史分类指标、匿名混淆矩阵和重新绘制的统计图 |
| `docs/` | 实验方法审查、输入接口与脱敏范围 |
| `scripts/` | 汇总图生成和发布清单检查 |
| `tests/` | 合成输入和汇总指标一致性检查 |

原始数据、样本级特征与标签、逐条预测、对象标识、位置／时间信息、数据库、完整报告、模型权重、Notebook 输出和原压缩包均不发布。详见[脱敏说明](docs/PRIVACY.md)。代码与实验整理用于研究展示，不是道路安全决策产品；当前没有充分的独立验证支持实际部署。

<a id="en"></a>
## English

A final-year project on sensor-based, three-class driving behavior classification across acceleration, braking and turning. This repository presents the feature-engineering methods, DNN architectures and aggregate experimental records without distributing the underlying observations or their source mappings.

### Technical work

The feature pipeline combines local-extrema geometry, piecewise linear fitting and integration into fixed-length 300-dimensional representations. A 512→256→128 baseline DNN uses batch normalization, dropout and L2 regularization. The imbalance experiment explores a larger DNN, focal loss and SMOTE. The original report also describes acquisition hardware and a cloud labeling platform; their implementation and private deployment assets are not included here.

### Recorded results and limitations

| Run | Reported accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Acceleration baseline | 0.9719 | 0.9384 | 0.9730 |
| Braking baseline | 0.9614 | 0.8600 | 0.9626 |
| Turning baseline | 0.8446 | 0.5124 | 0.8821 |
| Turning imbalance experiment | 0.8420 | 0.7244 | 0.8833 |

These historical figures are **not an independently validated test benchmark**. The archived implementation reused the evaluation set for training callbacks; the imbalance version also modified input features using true labels before splitting. Its classification report follows a decision-threshold adjustment, whereas `evaluate()` reported 0.8421 before that adjustment. See [the experiment audit](docs/EXPERIMENTS.md) before interpreting improvements.

### Corrected reference workflow

The new CLI separates training, validation and test partitions, optionally splits by local groups, resamples training data only, removes true-label-dependent feature enhancement, and uses argmax decisions. It emits aggregate metrics only. It has not been rerun on the private project dataset and does not reproduce or replace the historical table by assertion.

See the [validation record](docs/VALIDATION.md) for automated checks and synthetic training smoke tests. Install `requirements.txt` for plotting and tests, and `requirements-training.txt` for model training. Use the commands above and the [local input contract](docs/LOCAL_INPUT.md). Private inputs, models, per-example outputs and full source documents are deliberately absent. [Privacy scope](docs/PRIVACY.md) explains what is retained and excluded. This is a research artifact, not a deployable safety system.
