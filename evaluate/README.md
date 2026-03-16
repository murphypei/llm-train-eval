# Evaluate - 模型评测模块

基于配置驱动的模型输出评测工具，支持统计分布分析。

## 特点

- **配置驱动**：通过 YAML 配置定义评测维度
- **数据适配层**：每个任务独立的适配器，处理不同数据格式
- **通用指标**：长度分布、列表元素数量分布等可复用指标
- **多格式输出**：JSON 数据 + HTML 可视化报告

## 安装依赖

```bash
pip install pandas pyyaml
```

## 快速开始

### 1. 运行评测

```bash
# 评测指定任务
python -m evaluate.evaluate --task guide_copy

# 指定数据文件
python -m evaluate.evaluate --task guide_copy --data path/to/data.csv

# 指定输出目录
python -m evaluate.evaluate --task guide_copy --output results/
```

### 2. 配置评测维度

在 `tasks/{task_name}/config.yaml` 中配置：

```yaml
# 数据适配器
adapter:
  module: "adapter"
  class: "GuideCopyAdapter"
  create_func: "create_adapter"

# 评测维度
metrics:
  - name: "text_length"
    type: "LengthDistribution"
    description: "文本长度分布统计"
    params:
      field: "prompt_text"
      ranges:
        - [0, 50]
        - [50, 60]
        - [60, 70]
        - [70, 80]
        - [80, null]  # null 表示无穷大
      range_labels: ["<50", "50-60", "60-70", "70-80", ">80"]

  - name: "highlights_count"
    type: "ListLengthDistribution"
    description: "Highlights 数量分布"
    params:
      field: "highlights"
      ranges:
        - [0, 1]
        - [1, 2]
        - [2, 3]
        - [3, null]
      range_labels: ["0", "1", "2", ">3"]
      parse_json: true
```

## 支持的指标

| 指标 | 类型 | 说明 |
|------|------|------|
| `LengthDistribution` | 统计 | 文本长度分布统计 |
| `ListLengthDistribution` | 统计 | 列表元素数量分布 |

## 添加新任务

### 1. 创建任务目录

```
tasks/
└── your_task/
    ├── adapter.py          # 数据适配器
    ├── config.yaml         # 评测配置
    └── data.csv            # 数据文件
```

### 2. 实现数据适配器

```python
# tasks/your_task/adapter.py
from evaluate.adapter.base import BaseAdapter
import pandas as pd

class YourTaskAdapter(BaseAdapter):
    def load_data(self, data_path):
        # 读取数据
        df = pd.read_csv(data_path)

        # 转换为标准格式
        results = []
        for idx, row in df.iterrows():
            item = {
                "id": f"row_{idx}",
                "fields": {
                    "text": row["generated_text"],
                    "items": json.loads(row["items"]),
                },
                "metadata": {"row_index": idx}
            }
            results.append(item)
        return results

    def extract_field(self, item, field_name):
        return item["fields"].get(field_name)

def create_adapter(config):
    return YourTaskAdapter(config)
```

### 3. 编写配置

```yaml
# tasks/your_task/config.yaml
adapter:
  module: "adapter"
  class: "YourTaskAdapter"
  create_func: "create_adapter"

data:
  default_file: "data.csv"

metrics:
  - name: "text_length"
    type: "LengthDistribution"
    params:
      field: "text"
      ranges: [[0, 50], [50, 100], [100, null]]
      range_labels: ["<50", "50-100", ">100"]
```

### 4. 运行评测

```bash
python -m evaluate.evaluate --task your_task
```

## 项目结构

```
evaluate/
├── evaluate.py                    # 主评测入口
├── adapter/
│   ├── __init__.py
│   └── base.py                    # 适配器基类
├── metrics/
│   ├── __init__.py
│   ├── length_distribution.py     # 长度分布指标
│   └── list_length_distribution.py # 列表长度分布指标
└── tasks/
    └── guide_copy/
        ├── adapter.py             # 任务数据适配器
        ├── config.yaml            # 任务评测配置
        └── batch_result_*.csv     # 数据文件
```

## 输出示例

```
加载数据: evaluate/tasks/guide_copy/batch_result_0314.csv
共加载 5000 条数据

============================================================
📊 prompt_1_text_length
   Prompt 1 生成文本长度分布统计
============================================================
总计: 5000 条

分布统计:
  <50       :     82 (  1.6%)
  50-60     :   1402 ( 28.0%) ██████████████
  60-70     :   2608 ( 52.2%) ██████████████████████████
  70-80     :    828 ( 16.6%) ████████
  >80       :     80 (  1.6%)
```
