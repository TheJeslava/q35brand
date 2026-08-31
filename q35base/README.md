# Qwen3.5-9B XLRS 本地测试管线

这套管线独立实现 XLRS 数据读取、650 条确定性抽样、Qwen3.5-9B 多模态推理和 JSONL 结果写入，不依赖其它本地实验管线。

默认配置：

- 模型：`/root/autodl-tmp/checkpoints/Qwen3.5-9B`
- 数据：`/root/autodl-tmp/data/XLRS-Bench-lite-3080`
- 上下文上限：输入与生成合计严格不超过 16,384 tokens
- 输入图像：保留样本内全部图像，每张先转 RGB，再固定缩放到 1024×1024
- 推理：贪心解码、关闭 thinking、每条样本即时 flush 到 JSONL
- 答案协议：兼容单选和多选，多选输出按字母序紧凑拼接（例如 `ACD`）

650 条选择按每类整数 `index` 升序后均匀取 50 条，公式与 `650抽取方法` 相同。`remaining` 是该 650 条位置在完整 3,080 条数据中的严格补集，共 2,430 条。

下载并校验完整 3,080 条数据：

```bash
cd /root/autodl-tmp/q35base
python download_xlrs_full.py
```

先运行单元测试：

```bash
cd /root/autodl-tmp/q35base
python -m unittest -v test_run_xlrs_qwen35.py
```

650 条完整运行命令：

```bash
python run_xlrs_qwen35.py \
  --data-path /root/autodl-tmp/data/XLRS-Bench-lite-3080 \
  --model-path /root/autodl-tmp/checkpoints/Qwen3.5-9B \
  --selection 650 \
  --output runs/xlrs-qwen35-650.jsonl
```

完整数据集的剩余部分：

```bash
python run_xlrs_qwen35.py \
  --data-path /root/autodl-tmp/data/XLRS-Bench-lite-3080 \
  --model-path /root/autodl-tmp/checkpoints/Qwen3.5-9B \
  --selection remaining \
  --output runs/xlrs-qwen35-remaining-2430.jsonl
```

`--resume` 会根据已有 JSONL 中状态为 `ok` 的 `dataset_position` 跳过已完成样本。管线本身不含按样本数自动停止逻辑，便于人工终止和保留已写出的结果。

完整数据就绪后，按 650 再 2,430 的顺序运行并分别汇总：

```bash
cd /root/autodl-tmp/q35base
bash run_650_then_remaining.sh
```

复核两阶段严格覆盖全部位置、逐条验证 16K 上下文和 1024×1024 图像元数据，并生成合并指标：

```bash
python verify_xlrs_full_results.py
```

完整实验结果位于 `runs/xlrs-qwen35-full-650.jsonl` 和 `runs/xlrs-qwen35-full-remaining-2430.jsonl`；合并指标位于 `runs/xlrs-qwen35-full-combined.metrics.json`。
