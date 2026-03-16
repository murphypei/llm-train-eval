"""
基于 DeepEval 的评测主入口

支持通过配置文件驱动评测流程

Usage:
    # 评测指定任务
    python -m evaluate.evaluate --task guide_copy

    # 评测指定数据文件
    python -m evaluate.evaluate --task guide_copy --data path/to/data.csv

    # 指定输出目录
    python -m evaluate.evaluate --task guide_copy --output results/
"""

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.metrics.length_distribution import LengthDistributionMetric
from evaluate.metrics.list_length_distribution import ListLengthDistributionMetric


class TaskEvaluator:
    """
    任务评测器

    根据配置文件驱动评测流程
    """

    # 支持的指标类型映射
    METRIC_REGISTRY = {
        "LengthDistribution": LengthDistributionMetric,
        "ListLengthDistribution": ListLengthDistributionMetric,
    }

    def __init__(self, task_name: str, task_dir: Optional[Path] = None):
        """
        Args:
            task_name: 任务名称
            task_dir: 任务目录（默认 evaluate/tasks/{task_name}）
        """
        self.task_name = task_name
        self.task_dir = task_dir or Path(__file__).parent / "tasks" / task_name
        self.config: Dict[str, Any] = {}
        self.adapter = None

    def load_config(self, config_path: Optional[Path] = None) -> "TaskEvaluator":
        """
        加载任务配置

        Args:
            config_path: 配置文件路径（默认 task_dir/config.yaml）
        """
        if config_path is None:
            config_path = self.task_dir / "config.yaml"

        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        return self

    def load_adapter(self) -> "TaskEvaluator":
        """加载数据适配器"""
        adapter_config = self.config.get("adapter", {})

        module_name = adapter_config.get("module", "adapter")
        class_name = adapter_config.get("class", "GuideCopyAdapter")
        create_func = adapter_config.get("create_func", "create_adapter")

        # 动态加载适配器模块
        adapter_module_path = self.task_dir / f"{module_name}.py"

        if not adapter_module_path.exists():
            raise FileNotFoundError(f"适配器模块不存在: {adapter_module_path}")

        # 使用 importlib 动态加载
        spec = importlib.util.spec_from_file_location(f"task_adapter_{self.task_name}", adapter_module_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"无法加载适配器模块: {adapter_module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"task_adapter_{self.task_name}"] = module
        spec.loader.exec_module(module)

        # 获取适配器实例
        if hasattr(module, create_func):
            self.adapter = getattr(module, create_func)(adapter_config)
        elif hasattr(module, class_name):
            adapter_class = getattr(module, class_name)
            self.adapter = adapter_class(adapter_config)
        else:
            raise ValueError(f"适配器模块中找不到 {create_func} 函数或 {class_name} 类")

        return self

    def run(self, data_path: Optional[Path] = None, output_dir: Optional[Path] = None) -> Dict[str, Any]:
        """
        执行评测

        Args:
            data_path: 数据文件路径（默认使用配置中的 default_file）
            output_dir: 输出目录

        Returns:
            评测结果字典
        """
        # 确定数据文件路径
        if data_path is None:
            default_file = self.config.get("data", {}).get("default_file")
            if default_file:
                data_path = self.task_dir / default_file
            else:
                raise ValueError("未指定数据文件路径，且配置中无 default_file")

        # 加载数据
        print(f"加载数据: {data_path}")
        if self.adapter is None:
            raise ValueError("适配器未加载，请先调用 load_adapter()")
        data = self.adapter.load_data(data_path)
        print(f"共加载 {len(data)} 条数据")

        # 执行评测
        results = {
            "task": self.task_name,
            "data_file": str(data_path),
            "timestamp": datetime.now().isoformat(),
            "total_samples": len(data),
            "metrics": [],
        }

        # 获取数据项列表（从标准格式中提取 fields）
        data_items = [item.get("fields", item) for item in data]

        # 执行每个评测维度
        for metric_config in self.config.get("metrics", []):
            metric_result = self._run_metric(metric_config, data_items)
            results["metrics"].append(metric_result)

            # 打印结果
            self._print_metric_result(metric_result)

        # 保存结果
        if output_dir:
            self._save_results(results, output_dir)

        return results

    def _run_metric(self, metric_config: Dict[str, Any], data_items: List[Dict]) -> Dict[str, Any]:
        """执行单个评测维度"""
        metric_type = metric_config["type"]
        params = metric_config.get("params", {})

        # 获取指标类
        if metric_type not in self.METRIC_REGISTRY:
            raise ValueError(f"不支持的指标类型: {metric_type}")

        metric_class = self.METRIC_REGISTRY[metric_type]

        # 处理 ranges 参数（将 null 转为 inf）
        if "ranges" in params:
            params["ranges"] = [(start, float("inf") if end is None else end) for start, end in params["ranges"]]

        # 创建指标实例
        metric = metric_class(**params)

        # 执行评测
        result = metric.measure(data_items)
        result["config"] = metric_config

        return result

    def _print_metric_result(self, result: Dict[str, Any]):
        """打印评测结果"""
        config = result.get("config", {})
        name = config.get("name", result.get("metric_name", "Unknown"))
        description = config.get("description", "")

        print(f"\n{'=' * 60}")
        print(f"📊 {name}")
        if description:
            print(f"   {description}")
        print(f"{'=' * 60}")

        # 打印分布
        distribution = result.get("distribution", {})
        distribution_pct = result.get("distribution_pct", {})
        total = result.get("total_count", 0)

        print(f"总计: {total} 条")
        print(f"\n分布统计:")

        # 按标签顺序打印
        labels = config.get("params", {}).get("range_labels", list(distribution.keys()))
        for label in labels:
            count = distribution.get(label, 0)
            pct = distribution_pct.get(label, 0)
            bar = "█" * int(pct / 2)  # 简单可视化
            print(f"  {label:10s}: {count:6d} ({pct:5.1f}%) {bar}")

    def _save_results(self, results: Dict[str, Any], output_dir: Path):
        """保存评测结果"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{self.task_name}_{timestamp}"

        # 保存为 JSON
        json_path = output_dir / f"{base_name}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n✅ 结果已保存: {json_path}")

        # 生成 HTML 报告
        html_path = output_dir / f"{base_name}.html"
        self._generate_html_report(results, html_path)
        print(f"✅ 报告已生成: {html_path}")

    def _generate_html_report(self, results: Dict[str, Any], output_path: Path):
        """生成 HTML 报告"""
        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>评测报告 - {results['task']}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        h1 {{
            color: #333;
            border-bottom: 2px solid #4CAF50;
            padding-bottom: 10px;
        }}
        .summary {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metric-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metric-title {{
            font-size: 18px;
            font-weight: bold;
            color: #333;
            margin-bottom: 5px;
        }}
        .metric-desc {{
            color: #666;
            font-size: 14px;
            margin-bottom: 15px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #f8f9fa;
            font-weight: 600;
            color: #555;
        }}
        .bar-container {{
            width: 200px;
            background: #e9ecef;
            border-radius: 4px;
            height: 20px;
            position: relative;
        }}
        .bar {{
            background: #4CAF50;
            height: 100%;
            border-radius: 4px;
            transition: width 0.3s ease;
        }}
        .count {{
            font-weight: 600;
            color: #333;
        }}
        .pct {{
            color: #666;
            font-size: 14px;
        }}
        .info {{
            color: #666;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <h1>📊 评测报告 - {results['task']}</h1>

    <div class="summary">
        <h3>基本信息</h3>
        <p><strong>任务:</strong> {results['task']}</p>
        <p><strong>数据文件:</strong> {results['data_file']}</p>
        <p><strong>样本总数:</strong> {results['total_samples']}</p>
        <p><strong>评测时间:</strong> {results['timestamp']}</p>
    </div>
"""

        # 添加每个指标的结果
        for metric in results.get("metrics", []):
            config = metric.get("config", {})
            name = config.get("name", metric.get("metric_name", "Unknown"))
            desc = config.get("description", "")
            distribution = metric.get("distribution", {})
            distribution_pct = metric.get("distribution_pct", {})
            labels = config.get("params", {}).get("range_labels", list(distribution.keys()))

            html_content += f"""
    <div class="metric-card">
        <div class="metric-title">{name}</div>
        <div class="metric-desc">{desc}</div>
        <table>
            <thead>
                <tr>
                    <th>区间</th>
                    <th>数量</th>
                    <th>占比</th>
                    <th>可视化</th>
                </tr>
            </thead>
            <tbody>
"""

            for label in labels:
                count = distribution.get(label, 0)
                pct = distribution_pct.get(label, 0)
                bar_width = min(pct, 100)

                html_content += f"""
                <tr>
                    <td>{label}</td>
                    <td class="count">{count}</td>
                    <td class="pct">{pct:.1f}%</td>
                    <td>
                        <div class="bar-container">
                            <div class="bar" style="width: {bar_width}%"></div>
                        </div>
                    </td>
                </tr>
"""

            html_content += """
            </tbody>
        </table>
    </div>
"""

        html_content += """
</body>
</html>
"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)


def main():
    """主入口"""
    parser = argparse.ArgumentParser(description="基于 DeepEval 的模型评测工具")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="任务名称（对应 evaluate/tasks/ 下的目录名）",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="数据文件路径（覆盖配置中的 default_file）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录（默认任务目录下的 results/）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="配置文件路径（默认任务目录下的 config.yaml）",
    )

    args = parser.parse_args()

    # 创建评测器
    evaluator = TaskEvaluator(args.task)

    # 加载配置
    config_path = Path(args.config) if args.config else None
    evaluator.load_config(config_path)

    # 加载适配器
    evaluator.load_adapter()

    # 确定数据路径
    data_path = Path(args.data) if args.data else None

    # 确定输出目录
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = evaluator.task_dir / "results"

    # 执行评测
    results = evaluator.run(data_path=data_path, output_dir=output_dir)

    return results


if __name__ == "__main__":
    main()
