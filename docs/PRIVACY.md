# 发布范围与隐私 / Release scope and privacy

## 仅保留

- 不含实际观测值的算法与模型结构代码。
- 整体／匿名类别级 precision、recall、F1、accuracy、support 与混淆计数。
- 从上述统计重新生成的图表，以及方法和审查说明。

## 不发布

原始或切片后的 CSV／Excel、逐条特征矩阵、标签数组、逐样本预测、对象身份、样本编号、会话与采集时间、定位信息、数据来源映射、私人文件路径、数据库、密钥、训练权重、Notebook 输出、原始截图、完整报告、演示文稿、审批表及原压缩包。

保留驾驶行为识别的研究主题，但使用匿名类别编号，不发布与个体或来源之间的对应关系。整个 Git 仓库从经过审查的文件新建；原始材料从未加入其提交历史。

## 发布检查

`.gitignore` 默认拒绝文件，仅允许指定代码、文档和汇总产物；`release-manifest.json` 记录此次允许发布的精确文件与 SHA-256。

```bash
python scripts/audit_release.py
```

审查脚本核对清单、文件内容哈希及实际 Git 跟踪文件，检查常见密钥与私人路径。修改内容后需要人工重新审查清单；`.gitignore` 不能代替内容审查，也不能消除过去提交过的敏感内容。

统计结果仍有其适用范围和披露风险；本发布策略不是差分隐私或形式化匿名性证明。默认创建私有仓库，不自动更改公开状态。

## English

Only data-free algorithms, aggregate class-level metrics/counts, regenerated statistical figures and method documentation are released. Raw/processed observations, individual predictions, identifiers, locations/times, source mappings, private paths, weights, full source documents and their metadata are excluded.

The repository begins with a clean, reviewed file set rather than imported archive history. An exact hash manifest and allowlist audit supplement Git ignores. They do not constitute formal anonymization or differential privacy, and aggregate disclosure still warrants judgment. The initial repository is private.
