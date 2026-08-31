# x05 的 XLRS-650 抽取方法

此目录中的 `extract_xlrs_650.py` 是从 `x05/src/eval/infer_xlrs_lite.py`
独立出来的可运行版本，复现 `balanced-650` 的样本选择规则。

数据来源在 x05 中声明为：

- Dataset: `initiacms/XLRS-Bench-lite`
- Revision: `e540ee2aa745ce9a83784ae76541ddb7f79f03ac`
- 完整 train split: 3,080 条，13 个类别

抽取步骤是确定性的：

1. 按 13 个 `category` 分组。
2. 每组按整数 `index` 升序排列。
3. 每类取 50 个均匀分布的 offset。当总数为 `N`、抽取数为 `K`
   且 `K > 2` 时，第 `p` 个 offset 为：

   ```text
   floor((2 * p * (N - 2) + (K - 1)) / (2 * (K - 1)))
   ```

4. 将 13 类的位置合并，再按原数据集位置升序排列，得到
   `13 x 50 = 650` 条。

这不是随机抽样。`x05/run_scripts/run_balanced_50.sh` 中的
`--seed 20260721` 在样本选择完成后才设置给 PyTorch，因此不影响 650
条样本的身份。

归档的 x05 结果表明，实验时输入的本地数据已是每类 50 条的
650 子集；其保留的原始 `index` 与上述公式从 3,080 条完整集合中
计算出的结果一致。

## 使用

仅生成选择清单：

```bash
python extract_xlrs_650.py \
  --data-path /path/to/XLRS-Bench-lite \
  --selection-output xlrs650.selection.json
```

同时保存可由 `datasets.load_from_disk()` 加载的 650 条子集：

```bash
python extract_xlrs_650.py \
  --data-path /path/to/XLRS-Bench-lite \
  --selection-output xlrs650.selection.json \
  --subset-output XLRS-Bench-lite-650
```

运行单元测试：

```bash
python -m unittest -v test_extract_xlrs_650.py
```
