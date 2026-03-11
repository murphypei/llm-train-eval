# Eval - 基于 DeepEval 的评测模块

基于 [DeepEval](https://github.com/confident-ai/deepeval) 框架的 LLM 输出评测工具，支持规则检查和 LLM 主观评测。

## 安装依赖

```bash
pip install deepeval pandas openpyxl pyarrow
```

## 快速开始

### 1. 基础使用

```python
from deepeval import evaluate
from eval import LengthMetric, FormatMetric, create_style_metric, DataLoader

# 加载数据
test_cases = DataLoader.from_json(
    "data.json",
    mapping={"actual_output": "generated_text"}
)

# 定义指标
metrics = [
    LengthMetric(min_length=50, max_length=75),
    FormatMetric(),
    create_style_metric(),
]

# 运行评测
evaluate(test_cases=test_cases, metrics=metrics)
```

### 2. 支持的指标

#### 规则指标（代码检查）

| 指标                    | 说明     | 参数                           |
| ----------------------- | -------- | ------------------------------ |
| `LengthMetric`        | 字数检查 | `min_length`, `max_length` |
| `FormatMetric`        | 格式检查 | `forbidden_patterns`         |
| `HallucinationMetric` | 幻觉检测 | 自动检测天气/生日/星座/喜好    |

#### LLM 指标（模型评测）

| 指标                            | 说明                   |
| ------------------------------- | ---------------------- |
| `create_style_metric()`       | 风格贴合度（活泼可爱） |
| `create_relevance_metric()`   | 主题相关性             |
| `create_naturalness_metric()` | 表达自然度             |
| `LLMJudgeMetric`              | 自定义 Prompt 评测     |

### 3. 数据加载

```python
from eval import DataLoader

# JSON
 cases = DataLoader.from_json("data.json", mapping={"actual_output": "text"})

# Excel
 cases = DataLoader.from_excel("data.xlsx", mapping={"actual_output": "answer"})

# Parquet
 cases = DataLoader.from_parquet("data.parquet")

# CSV
 cases = DataLoader.from_csv("data.csv")

# 自动识别格式
 cases = DataLoader.auto_load("data.json")
```

字段映射支持嵌套路径：

```python
mapping = {
    "input": "user_info",           # 直接字段
    "actual_output": "output.text", # 嵌套字段
    "context": "questions.0",       # 数组索引
}
```

### 4. 自定义 LLM 评测

```python
from eval.metrics import LLMJudgeMetric

metric = LLMJudgeMetric(
    name="Custom Score",
    criteria="评估创意性",
    prompt_template="""
评估以下文案的创意性（1-10分）：

{{output}}

输出JSON格式：
{"score": 分数, "reason": "理由"}
""",
    threshold=0.7,
)
```

## 运行示例

```bash
# 单条评测示例
python eval/example.py single

# 批量评测示例
python eval/example.py batch

# 完整流程（生成+评测）
python eval/example.py custom
```

## 项目结构

```
eval/
├── __init__.py              # 模块导出
├── metrics/                 # 评测指标
│   ├── length_metric.py     # 字数检查
│   ├── format_metric.py     # 格式检查
│   ├── hallucination_metric.py  # 幻觉检测
│   └── llm_judge_metric.py  # LLM评测基类
├── data/                    # 数据加载
│   └── loader.py            # 统一数据加载器
├── example.py               # 使用示例
└── README.md                # 本文档
```

## 与 DeepEval 的关系

本模块基于 DeepEval 框架：

- 继承 `deepeval.metrics.BaseMetric` 实现自定义指标
- 使用 `deepeval.test_case.LLMTestCase` 作为数据格式
- 使用 `deepeval.evaluate()` 执行批量评测

只额外提供：

1. 数据加载器（支持多种格式 + 字段映射）
2. 预设的评测指标（长度、格式、幻觉、风格等）
3. 对接现有的 DeepSeek 调用
