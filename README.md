# Sensor-Based Driving Behavior Classification
### 基于车载传感器的异常驾驶行为强度识别 · Final Year Project

[中文](#中文) · [English](#english)

---

## 中文

### 项目概述

本毕业设计研究如何利用车载惯性传感器信号识别不同强度的驾驶行为，分别对 **加速（Acceleration）、制动（Braking）和转弯（Turning）** 建立三分类模型。

本展示版统一使用 `class_0/1/2`，不公开类别含义映射、具体样本或数据来源。

项目的重点不是简单判断“正常 / 异常”，而是进一步区分驾驶动作的强度。整体工作包括车载数据采集设备、云端数据录入与人工标注平台、时序信号特征工程，以及面向三类驾驶行为的 DNN 分类实验。

本仓库仅包含数据无关的方法代码、历史汇总结果和文档。以下硬件与平台工作依据最终报告介绍，相关设计文件、部署资产和完整系统不包含在本仓库。

### 项目工作

#### 1. 车载传感器采集原型

- 设计并焊接定制 PCB，集成三轴加速度计 / 陀螺仪、GPS、Raspberry Pi 控制板及相关供电和通信模块。
- 设计并 3D 打印 ASA 外壳，用于固定和保护车载电子组件；项目报告记录了从 PLA、ABS 到 ASA 的材料迭代过程，以解决车内高温环境下外壳变形的问题。
- 完成真实驾驶场景的数据采集；本展示版不披露具体采集规模、时段和来源映射。

#### 2. 云端数据录入与人工标注平台

- 使用 XAMPP 搭建 Apache、PHP 与 SQL 数据存储环境，提供用户注册、登录、Session 管理和数据提交流程。
- 支持按车辆和采集时段组织人工标注，改善早期仅记录行为类别而缺少上下文信息的问题。
- 针对多名标注者之间的时间点和强度判断差异，结合传感器曲线进行标签校准，并修正人工标注相对真实驾驶事件的时间延迟。

#### 3. 时序特征工程

报告以加速度导数时序信号为研究对象；此处不披露原始字段名与输入来源映射，并构建三组互补特征：

| 特征 | 描述 | 目的 |
|---|---|---|
| Local Extreme Derived Line Segment Feature | 基于局部极值点与基线的线段表示 | 描述峰值形态及动作响应区间 |
| Piecewise Linear Fitting Feature | 对上升段和下降段分别进行线性拟合 | 描述动作变化趋势与斜率 |
| Numerical Integral Energy Feature | 使用梯形积分计算曲线面积 | 描述整体变化量与能量累积 |

经过数据清理、特征生成、均匀采样和维度对齐后，每个样本形成 **300 维特征向量**，用于后续分类。

#### 4. DNN 分类与类别不平衡处理

- 建立三个独立的三分类任务，分别识别加速、制动和转弯强度。
- 基线网络采用全连接 DNN，隐藏层规模为 `512 → 256 → 128`，结合 ReLU、Batch Normalization、Dropout 和 L2 正则化。
- 转弯任务存在明显长尾分布：报告中的匿名类别比例为 `class 0: 94.2%`、`class 1: 4.5%`、`class 2: 1.3%`。
- 针对转弯任务，实验组合使用 Focal Loss、类别权重、SMOTE 过采样、特征增强、决策阈值调整和更大容量的 DNN，以探索少数类识别；其中依赖真实标签的增强和后置阈值调整存在评估问题，不能视为已验证的有效改进。

### 系统流程

```mermaid
flowchart TD
    A["车载传感器<br/>加速度 / 角速度 / GPS"] --> B["Raspberry Pi 采集原型"]
    B --> C["真实驾驶数据采集"]
    C --> D["私有 Web 标注平台<br/>PHP / XAMPP / SQL"]
    D --> E["人工标签校准<br/>时间对齐与一致性处理"]

    F["私有建模输入<br/>与采集原型分开评估"] --> G["信号清理与特征提取"]
    G --> H["300 维特征向量"]
    H --> I["DNN 三分类模型"]
    I --> J["匿名类别预测"]
    J --> K["仅保留汇总指标与混淆矩阵"]
    E -.-> L["采集与标注流程验证"]
```

> **实验数据边界：** 最终报告明确说明，自采人工标注数据没有用于正式模型训练。因此，下方指标不能用来证明采集原型与分类模型已完成端到端验证。本展示版不披露训练数据的具体来源、字段或样本对应关系。

### 历史实验结果

以下为最终报告及归档实验记录中的汇总结果。转弯基线与改进实验采用报告改进对比表中的数值：

| 任务 / 实验 | 历史报告准确率 | Macro F1 | Weighted F1 | 评估样本总数 |
|---|---:|---:|---:|---:|
| 加速基线 | **97.19%** | **0.9384** | 0.9730 | 17,279 |
| 制动基线 | **96.14%** | **0.8600** | 0.9626 | 20,321 |
| 转弯基线 | 84.46% | 0.5124 | 0.8821 | 40,191 |
| 转弯不平衡处理实验 | 84.20% | **0.7244** | 0.8833 | 40,191 |

转弯任务的类别级变化：

| 类别 | 指标 | 原始实验 | 改进实验 |
|---|---|---:|---:|
| `class_1` | F1 | 0.3080 | 0.3127 |
| `class_2` | Precision | 0.2478 | 0.9111 |
| `class_2` | Recall | 0.4202 | 0.9943 |
| `class_2` | F1 | 0.3117 | **0.9509** |

**结果解读：**

- 加速与制动任务的基线结果较好，Accuracy 分别为 97.19% 和 96.14%。
- 转弯任务的 Macro F1 从改进对比表中的 0.5124 提升到 0.7244；匿名类别 `class_2`的 F1 从 0.3117 提升到 0.9509。
- 匿名类别 `class_1`的 F1 仅从 0.3080 变化到 0.3127，仍然是明显短板。
- 转弯 Accuracy 从 84.46% 变为 84.20%，并没有提升。历史记录的变化集中于宏平均指标与 `class_2`；受评估协议影响，不能据此确认实际识别能力提升。

> **实验可信度说明：** 上述是历史报告 / 日志中的汇总数字，不应视为经过严格独立测试集验证的泛化成绩。归档流程存在评估集被训练回调复用、改进实验中依据真实标签进行特征增强、后置阈值调整，以及报告与代码快照超参数不完全一致等问题。因此，不能将 Macro F1 的变化单独归因于 Focal Loss 或 SMOTE。详细审查见 [实验方法与证据审查](docs/EXPERIMENTS.md)。论文前面的总体结果表将转弯基线 Macro F1 写为 **0.4772**，后续改进对比表为 **0.5124**；归档分类报告中 Macro F1 为 0.5124、Macro Precision 为 0.4772。本文采用与归档分类报告及后续对比表一致的 0.5124，保留差异，不推定论文差异的原因。

![历史汇总指标](results/figures/metrics.png)

![匿名类别混淆矩阵](results/figures/confusion_matrices.png)

转弯不平衡实验的 `evaluate()` 准确率为 84.21%，后置阈值调整后的分类报告为 84.20%；表中使用后者，与 F1 指标口径一致。

### 代码与复现

本仓库提供的是经过整理的参考实现，不包含原始驾驶数据。当前整理版训练入口修正了部分历史实验协议问题，但**尚未使用原始私有数据重新训练**，不能宣称复现了上表的历史结果。

以下命令从仓库根目录运行。安装基础依赖并运行检查：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/plot_results.py
```

**发布审计说明：** `python scripts/audit_release.py` 是已有的初始发布清单检查。本次仅更新 README，`release-manifest.json` 保留原发布哈希，因此该命令会报 `Changed file: README.md`；这不表示测试通过，也不应绕过或忽略其他文件的差异。其余文件仍应与原清单一致。

[验证记录](docs/VALIDATION.md)记录的是初始发布时的 7 项检查和合成训练，不代表真实数据效果。

如需使用自己有权处理的数据运行训练入口，请安装训练依赖，并按 [本地输入接口](docs/LOCAL_INPUT.md) 准备仓库外的 NPZ 文件：

```bash
python -m pip install -r requirements-training.txt

python src/train.py \
  --input /private/path/input.npz \
  --variant baseline \
  --output runs/baseline
```

`/private/path/input.npz` 是占位路径，需替换为你本地已授权的真实文件；`runs/baseline` 是新建输出目录，不是仓库自带数据。

输入接口要求 `X` 为 `N × 300` 特征矩阵、`y` 为取值 `0/1/2` 的一维标签数组；可选 `groups` 用于本地分组划分。没有分组信息时，只能进行行级分层划分，不能据此证明跨车辆或跨采集会话泛化。

### 仓库结构

| 目录 | 内容 |
|---|---|
| `src/` | 数据无关的特征处理函数、模型定义和整理后的训练入口 |
| `results/` | 历史汇总指标、匿名混淆矩阵和重新绘制的统计图 |
| `docs/` | 实验审查、本地输入接口、验证记录与隐私说明 |
| `scripts/` | 汇总图生成和发布清单检查 |
| `tests/` | 合成输入、数据划分隔离和汇总指标一致性检查 |

### 局限性与后续工作

- **类别不平衡：** 中等强度转弯仍难以区分，需要补充真实少数类样本。
- **特征范围：** 当前采用有限的手工信号特征，未来可研究角速度、车速和方向盘角度等信息。
- **标签与感知差异：** 客观传感器阈值不完全等同于驾驶者或乘客的主观感受，后续需要更系统的人类感知标签。
- **泛化验证：** 需要在授权数据上采用按车辆 / 会话隔离的划分、消融实验和多随机种子评估。
- **模型结构：** 可进一步评估时序模型（如 LSTM 或 CNN-LSTM）对转弯动态模式的建模效果。

### 隐私与使用边界

原始驾驶记录、样本级特征与标签、逐条预测、车辆 / 人员标识、位置与时间信息、数据库、完整报告和模型权重均不在本仓库发布。此处代码用于研究展示与方法审阅，**不是可直接部署的道路安全决策系统**。更多信息见 [脱敏与隐私范围](docs/PRIVACY.md)。

---

## English

### Overview

This final-year project investigates sensor-based classification of driving intensity across three behaviours: **acceleration, braking, and turning**. Each task has three classes, represented here as `class_0/1/2`. Class meanings, individual observations and source mappings are withheld.

The work combines an in-vehicle sensing prototype, a web-based data collection and manual-annotation workflow, handcrafted time-series feature engineering, and task-specific Deep Neural Network (DNN) classifiers. A central modelling challenge is the highly imbalanced turning dataset, where medium- and high-intensity examples are rare.

**Repository scope.** This is a sanitized research release. It includes selected data-independent feature-processing and model code, aggregate historical results, documentation, and synthetic-data checks. It excludes original driving records, sample-level labels, private data mappings, the full hardware design package, cloud deployment assets, trained weights, and the complete university report.

The hardware and platform overview below is based on the final report; their design and deployment assets are not included in this repository.

### Project components

1. **In-vehicle sensing prototype**
   - Designed and assembled a custom PCB integrating inertial sensing, GPS, a Raspberry Pi controller, and supporting power / communication modules.
   - Designed a 3D-printed ASA enclosure. The report documents material iteration from PLA and ABS to ASA to address heat-related enclosure deformation in vehicles.
   - Collected field data; collection scale, periods and source mappings are withheld in this release.

2. **Web-based collection and annotation workflow**
   - Built a PHP/XAMPP and SQL-backed workflow with user registration, authentication, session management, and structured submissions.
   - Extended annotation records with vehicle and collection-period context.
   - Calibrated manual labels against sensor traces to reduce annotator disagreement and reaction-time offsets.

3. **Time-series feature engineering**
   - Studied acceleration-derived time-series signals, without disclosing original field names or input-source mappings.
   - Extracted three complementary descriptors: local-extrema line-segment geometry, piecewise linear fitting, and numerical integral energy.
   - Cleaned and resampled the extracted representation into a fixed **300-dimensional feature vector**.

4. **DNN classification and imbalance experiments**
   - Trained separate three-class classifiers for acceleration, braking, and turning.
   - Used a fully connected baseline DNN with hidden layers `512 → 256 → 128`, ReLU activations, batch normalization, dropout, and L2 regularization.
   - Investigated a combined imbalance-handling strategy for turning using Focal Loss, class weighting, SMOTE, feature enhancement, decision-threshold adjustment, and a larger DNN.

### Important evaluation boundary

The final report states that the project's self-collected, manually annotated data was not used for formal model training. The recorded model metrics therefore do not validate the collection prototype and classifier as an integrated end-to-end system. Specific training-data sources and sample mappings are withheld.

### Recorded results

The table below follows the final report's model-improvement comparison table for the turning baseline:

| Task / experiment | Historical reported accuracy | Macro F1 | Weighted F1 | Evaluation samples |
|---|---:|---:|---:|---:|
| Acceleration baseline | **97.19%** | **0.9384** | 0.9730 | 17,279 |
| Braking baseline | **96.14%** | **0.8600** | 0.9626 | 20,321 |
| Turning baseline | 84.46% | 0.5124 | 0.8821 | 40,191 |
| Turning imbalance experiment | 84.20% | **0.7244** | 0.8833 | 40,191 |

For anonymous turning category `class_2`, the reported F1-score increased from `0.3117` to `0.9509`; for `class_1`, it changed only from `0.3080` to `0.3127`. Turning accuracy did not improve (84.46% to 84.20%). The recorded change is concentrated in macro-averaged metrics and `class_2`; the evaluation caveats below prevent treating this as verified improvement in real-world recognition.

**Evaluation caveat.** These are historical report / log aggregates, not an independently validated generalization benchmark. The archived workflow reused the evaluation partition for training callbacks; the imbalance experiment applied true-label-dependent feature enhancement before splitting; a post-hoc threshold adjustment was used; and the report and source snapshot contain hyperparameter discrepancies. The combined experiment also changed multiple factors, so the gain cannot be attributed to Focal Loss or SMOTE alone. The earlier report summary lists turning-baseline Macro F1 as **0.4772**, whereas the later comparison lists **0.5124**. The archived classification report records Macro F1 = 0.5124 and Macro Precision = 0.4772. This README follows the archive and later comparison, without assuming the cause of the discrepancy. The threshold-adjusted classification report accuracy is 84.20%, versus 84.21% from the preceding `evaluate()` call. See the [experiment audit](docs/EXPERIMENTS.md).

### Reproducibility

The reference training entry point is a cleaned reference workflow. It separates training, validation, and test partitions, applies resampling to training data only, removes true-label-dependent feature modification, and avoids test-time threshold tuning. It has **not** been retrained on the original private dataset and does not claim to reproduce the historical table.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/plot_results.py
```

**Release-audit limitation:** `python scripts/audit_release.py` verifies the original release manifest. Because this update changes README only, its recorded hash is intentionally unchanged, so the audit reports `Changed file: README.md`. This is an expected audit failure, not a passing check; all other original hashes must still match. See the [initial validation record](docs/VALIDATION.md) for the scope of historical synthetic checks.

Run the commands above from the repository root. The input path in the training example is a placeholder for your own authorized local file, and the output directory must be new. For training on data you are authorized to use, install `requirements-training.txt` and follow the [local input contract](docs/LOCAL_INPUT.md). The NPZ input contains `X` (`N × 300`), `y` (integer labels `0/1/2`), and optional `groups` for local group-aware splitting.

### Repository layout

| Path | Description |
|---|---|
| `src/` | Data-independent feature functions, model definitions, and cleaned training entry point |
| `results/` | Aggregate historical metrics, anonymized confusion matrices, and regenerated plots |
| `docs/` | Experiment audit, local input contract, validation record, and privacy scope |
| `scripts/` | Aggregate-plot generation and release-manifest audit |
| `tests/` | Synthetic-input, partition-isolation, and aggregate-consistency checks |

### Limitations and future work

- Collect more medium- and high-intensity turning examples.
- Evaluate additional signals such as angular velocity, vehicle speed, and steering-wheel angle.
- Incorporate human-perception labels alongside objective sensor-derived labels.
- Validate generalization using vehicle- or session-disjoint splits, ablations, and repeated runs.
- Evaluate temporal architectures such as LSTM and CNN-LSTM for complex turning patterns.

### Privacy and intended use

Original driving records, sample-level features and labels, per-example predictions, vehicle / person identifiers, location and timestamp information, databases, the complete report, and trained weights are intentionally excluded. This repository is a research artifact for method review, **not a deployable road-safety decision system**. See [privacy scope](docs/PRIVACY.md).
