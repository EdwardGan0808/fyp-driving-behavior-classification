# 本地输入接口 / Local input contract

原始数据不随仓库提供。仅在本地使用自己有权处理的数据，并把输入存放在仓库之外。

`src/train.py` 接收一个本地 NPZ，包含：

| 键 | 形状 / 类型 | 含义 |
|---|---|---|
| `X` | N × 300，有限数值 | 预先生成的特征；不包含身份、位置或文本列 |
| `y` | N，一维整数 | 匿名类别 0、1、2，三类均需存在 |
| `groups`（可选） | N，一维非对象数组 | 仅用于本地分组划分的匿名分组键，不导出 |

这些名称是新接口约定，不披露原数据列名、文件映射或样本意义。`np.load` 禁止 pickle。分组划分要求每个分区包含三类，否则报错；不能为取得更好测试结果反复试种子。

纯特征函数 `features.process_with_features(points, config)` 接受通用二维数值点，以及调用方提供的 `base_value`、`downsample_size`。它来自原项目计算逻辑，可能对平坦信号、极值不足或拟合失败采用回退行为。原始切片方式、物理标定与数据字段映射未发布；使用者必须自行验证自己的输入约定，不能据此声称精确重现原始数据处理。

输出只能写入仓库 `runs/` 下的新目录，默认不保存模型、逐条预测或分组键。输出含汇总指标与每轮训练统计，仍应审查后再决定是否分享；它不自动加入历史结果。

## English

Provide an authorized NPZ outside the repository: finite `X` of shape N×300, one-dimensional `y` with classes 0/1/2, and optional non-object `groups`. No original schema, identity mapping or sample semantics are distributed. Group keys are used only locally and never exported. Training outputs are restricted to a fresh directory under `runs/`, which is ignored by Git.

Feature extraction functions are retained from the historical implementation, including numerical fallbacks. Segmentation, calibration and private source mappings are intentionally excluded. This interface is a reference contract, not a substitute for the withheld data.
