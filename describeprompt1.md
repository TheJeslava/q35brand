# XLRS 结尾处理范式

## 1. 范式目标

结尾处理阶段负责将原始题目、全局略缩图、前序阶段获得的局部视觉证据以及 `CO` 总结字段，组织为一次最终大模型调用。

最终大模型的任务是根据这些内容回答原始 XLRS 选择题。该阶段不再生成操作计划，也不向模型提供数据集参考答案。

## 2. 输入内容

每个样本的结尾处理需要以下内容：

- 原始问题文本。
- 原始题目选项，保留选项内容和原始顺序。
- 该样本的一张全局略缩图。
- 按原始操作顺序排列的 `BX`、`YP`、`TH` 视觉证据。
- `CO` 字段中的 `description`。
- XLRS 类别对应的官方答案输出提示
```

如果样本含有多张原始图片，如何生成单张全局略缩图由前序阶段决定。结尾处理阶段只接收并输入一张全局略缩图。

## 3. 总体排列顺序

每个样本的最终输入严格按照以下顺序排列：

```text
原始问题与全部选项
→ 全局略缩图提示
→ 全局略缩图
→ 第一个 BX、YP 或 TH 证据的文本
→ 第一个证据的图像
→ 第二个 BX、YP 或 TH 证据的文本
→ 第二个证据的图像
→ ……
→ CO 证据整合指令
→ XLRS 类别对应的官方答案输出提示
```

全局略缩图必须位于所有局部证据之前，并且每个样本只能输入一次。不能在每个操作前重复输入全局略缩图。

`BX`、`YP`、`TH` 证据必须保持 Stage 0 `operations` 数组中的原始相对顺序。每段证据文本后必须立即放置与其对应的证据图像。

## 4. 原始问题与选项



## 5. 全局略缩图

原始问题与选项之后，输入以下固定提示：

```text
This is a global thumbnail of the question image.
```

紧接着输入该样本唯一的一张全局略缩图。

全局略缩图只承担整体视觉上下文的作用，不分配 Evidence 编号。

## 6. Evidence 编号

进入最终输入的局部证据依次编号为：

```text
E01, E02, E03, ...
```

编号规则如下：

- 只对 `BX`、`YP`、`TH` 证据编号。
- 按这些证据在原始操作列表中的相对顺序连续编号。
- 每个样本从 `E01` 开始。
- 每个 Evidence 对应一段文本和一张图像。
- `WR` 不进入最终输入，也不占用 Evidence 编号。

## 7. BX 证据

BX 证据文本使用以下格式：

```text
Evidence {evidence_id}

Instruction:
{operation.description}

Source bounding box:
[x1, y1, x2, y2]

The following image shows the corresponding bounding-box region.
```

该段文本之后立即输入 BX 对应的局部证据图。



## 8. YP 证据

YP 证据文本使用以下格式：

```text
Evidence {evidence_id}

Instruction:
{operation.description}

Requested region:
{operation.target.region}

The following image shows the requested region.
```

该段文本之后立即输入 YP 对应的局部证据图。



## 9. TH 证据

TH 证据文本使用以下格式：

```text
Evidence {evidence_id}

Instruction:
{operation.description}

Broader region:
{operation.target.region}

Requested objects:
- {object_1}
- {object_2}
- {object_3}

The following image shows the localized objects in the requested region.
```

`Requested objects` 必须保持 `operation.target.objects` 中的原始顺序。该段文本之后立即输入 TH 对应的物体定位证据图。


## 10. WR 处理

`WR` 在结尾处理输入中完全省略：

- 不输入 `WR` 代码。
- 不输入 `WR` 的 `description`。
- 不输入 `scope: entire image`。
- 不为 `WR` 创建 Evidence 文本。
- 不为 `WR` 创建 Evidence 图像。
- 不为 `WR` 分配 Evidence 编号。

如果一个样本只有 `WR`，最终输入中仍保留样本开头的唯一全局略缩图，然后直接进入 `CO` 和官方答案输出提示。

## 11. CO 与最终答题提示

所有 `BX`、`YP`、`TH` 证据输入完毕后，添加最后一段文本：

```text
Evidence integration instruction:
{conclusion.description}

Answer the original multiple-choice question using the evidence above.

{category_specific_official_answer_prompt}
```

其中，类别对应的官方答案提示必须是整个最终输入的最后一句。




## 12. 最终多模态消息结构

最终消息使用图文交错结构：

```python
content = [
    {"type": "text", "text": question_and_options_text},

    {"type": "text", "text": "This is a global thumbnail of the question image."},
    {"type": "image", "image": global_thumbnail},

    {"type": "text", "text": evidence_e01_text},
    {"type": "image", "image": evidence_e01_image},

    {"type": "text", "text": evidence_e02_text},
    {"type": "image", "image": evidence_e02_image},

    # 其余 BX、YP、TH 证据继续按原始顺序交错排列。

    {"type": "text", "text": conclusion_and_answer_prompt},
]
```

如果没有任何 `BX`、`YP`、`TH` 证据，则结构为：

```python
content = [
    {"type": "text", "text": question_and_options_text},
    {"type": "text", "text": "This is a global thumbnail of the question image."},
    {"type": "image", "image": global_thumbnail},
    {"type": "text", "text": conclusion_and_answer_prompt},
]
```


