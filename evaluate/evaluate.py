"""
模型评测主入口

支持通过配置文件驱动评测流程

Usage:
    # 评测指定任务（所有配置从 config.yaml 读取）
    python -m evaluate.evaluate --task guide_copy
"""

import argparse
import importlib.util
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.metrics.highlights_continuity_metric import HighlightsContinuityMetric
from evaluate.metrics.length_distribution import LengthDistributionMetric
from evaluate.metrics.list_length_distribution import ListLengthDistributionMetric
from evaluate.metrics.llm_judge_metric import LLMJudgeMetric


class TaskEvaluator:
    """
    任务评测器

    根据配置文件驱动评测流程
    """

    # 支持的指标类型映射
    METRIC_REGISTRY = {
        "HighlightsContinuity": HighlightsContinuityMetric,
        "LengthDistribution": LengthDistributionMetric,
        "ListLengthDistribution": ListLengthDistributionMetric,
        "LLMJudge": LLMJudgeMetric,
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
        self.task_metrics_module = None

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

    def run(self) -> Dict[str, Any]:
        """
        执行评测

        所有配置从 self.config 中读取

        Returns:
            评测结果字典
        """
        # 从配置中读取数据文件路径
        data_config = self.config.get("data", {})
        data_file = data_config.get("file", "data.csv")
        data_path = self.task_dir / data_file

        if not data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {data_path}")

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

        # 收集所有 bad cases
        all_bad_cases = []

        # 获取 LLM Judge 配置（默认启用）
        llm_judge_config = self.config.get("llm_judge", {})
        llm_judge_enabled = llm_judge_config.get("enabled", True)

        # 定义 LLM Judge 类型
        llm_judge_types = ["create_relevance_metric", "create_accuracy_metric", "create_completeness_metric", "LLMJudge"]

        # 执行每个评测维度
        for metric_config in self.config.get("metrics", []):
            # 如果 LLM Judge 被禁用，跳过 LLM 相关评测
            if not llm_judge_enabled and metric_config.get("type") in llm_judge_types:
                print(f"\n⏭️  跳过 LLM Judge 评测: {metric_config.get('name', 'unknown')} (已禁用)")
                continue

            metric_result = self._run_metric(metric_config, data_items)
            results["metrics"].append(metric_result)

            # 打印结果
            self._print_metric_result(metric_result)

            # 收集 bad cases
            bad_cases = self._extract_bad_cases(metric_config, metric_result)
            all_bad_cases.extend(bad_cases)

        # 保存结果
        output_config = self.config.get("output", {})
        output_dir = self.task_dir / output_config.get("dir", "results")
        self._save_results(results, output_dir)

        # 保存 bad cases
        if all_bad_cases:
            self._save_bad_cases(all_bad_cases, output_dir)

        return results

    def _extract_bad_cases(self, metric_config: Dict[str, Any], metric_result: Dict[str, Any]) -> List[Dict]:
        """从评测结果中提取 bad cases"""
        bad_cases = []
        metric_name = metric_config.get("name", "unknown")
        metric_type = metric_config.get("type", "unknown")

        # HighlightsContinuity 类型的 bad case 提取
        if metric_type == "HighlightsContinuity":
            for result in metric_result.get("results", []):
                if not result.get("passed", True):
                    bad_case = {
                        "metric_name": metric_name,
                        "metric_type": metric_type,
                        "index": result.get("index"),
                        "text": result.get("text"),
                        "highlights": result.get("highlights"),
                        "failure_reasons": result.get("failure_reasons", []),
                        "details": result.get("details", []),
                    }
                    bad_cases.append(bad_case)

        # LLM Judge 类型的 bad case 提取（未通过的）
        elif metric_type in ["create_relevance_metric", "create_accuracy_metric", "create_completeness_metric", "LLMJudge"]:
            for result in metric_result.get("results", []):
                if not result.get("passed", True):
                    bad_case = {
                        "metric_name": metric_name,
                        "metric_type": metric_type,
                        "index": result.get("index"),
                        "input": result.get("input"),
                        "output": result.get("output"),
                        "score": result.get("score"),
                        "threshold": metric_result.get("threshold"),
                        "reason": result.get("reason"),
                    }
                    bad_cases.append(bad_case)

        return bad_cases

    def _save_bad_cases(self, bad_cases: List[Dict], output_dir: Path):
        """保存 bad cases 到 JSON 文件"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 按 metric_name 分类
        categorized_bad_cases = {}
        for case in bad_cases:
            metric_name = case.get("metric_name", "unknown")
            if metric_name not in categorized_bad_cases:
                categorized_bad_cases[metric_name] = []
            categorized_bad_cases[metric_name].append(case)

        # 保存到文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bad_case_path = output_dir / f"bad_cases_{timestamp}.json"

        bad_case_data = {
            "task": self.task_name,
            "timestamp": datetime.now().isoformat(),
            "total_bad_cases": len(bad_cases),
            "categorized": categorized_bad_cases,
        }

        with open(bad_case_path, "w", encoding="utf-8") as f:
            json.dump(bad_case_data, f, ensure_ascii=False, indent=2)

        print(f"\n⚠️ 发现 {len(bad_cases)} 个异常案例，已保存: {bad_case_path}")

        # 打印各类别数量
        for metric_name, cases in categorized_bad_cases.items():
            print(f"  - {metric_name}: {len(cases)} 条")

    def _load_task_metrics_module(self):
        """加载任务特定的指标模块"""
        if self.task_metrics_module is not None:
            return self.task_metrics_module

        metrics_module_path = self.task_dir / "metrics.py"
        if not metrics_module_path.exists():
            return None

        spec = importlib.util.spec_from_file_location(f"task_metrics_{self.task_name}", metrics_module_path)
        if spec is None or spec.loader is None:
            return None

        module = importlib.util.module_from_spec(spec)
        sys.modules[f"task_metrics_{self.task_name}"] = module
        spec.loader.exec_module(module)
        self.task_metrics_module = module
        return module

    def _run_metric(self, metric_config: Dict[str, Any], data_items: List[Dict]) -> Dict[str, Any]:
        """执行单个评测维度"""
        metric_type = metric_config["type"]
        params = metric_config.get("params", {}).copy()

        # 如果是 LLM Judge 类型，添加全局采样配置和限流配置
        llm_judge_types = ["create_relevance_metric", "create_accuracy_metric", "create_completeness_metric", "LLMJudge"]
        if metric_type in llm_judge_types:
            sampling_config = self.config.get("sampling", {})
            if "max_samples" in sampling_config and "max_samples" not in params:
                params["max_samples"] = sampling_config["max_samples"]
            # 添加请求间隔配置（限流控制）
            llm_judge_config = self.config.get("llm_judge", {})
            if "request_interval" in llm_judge_config and "request_interval" not in params:
                params["request_interval"] = llm_judge_config["request_interval"]

        # 获取指标类
        if metric_type in self.METRIC_REGISTRY:
            metric_class = self.METRIC_REGISTRY[metric_type]
        else:
            # 尝试从任务特定模块加载
            task_module = self._load_task_metrics_module()
            if task_module and hasattr(task_module, metric_type):
                metric_class = getattr(task_module, metric_type)
            else:
                raise ValueError(f"不支持的指标类型: {metric_type}")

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
        metric_type = config.get("type", "")

        # 检查是否启用详细输出（默认开启）
        output_config = self.config.get("output", {})
        verbose = output_config.get("verbose", True)

        print(f"\n{'=' * 60}")
        print(f"📊 {name}")
        if description:
            print(f"   {description}")
        print(f"{'=' * 60}")

        if not verbose:
            # 静默模式：只打印最简洁的信息
            if "pass_rate" in result:
                print(f"  通过率: {result.get('pass_rate', 0):.1f}%")
            elif "avg_score" in result:
                print(f"  平均分: {result.get('avg_score', 0):.2f}")
            return

        # 判断结果类型：分布型或 LLM Judge 型
        if "distribution" in result:
            # 分布型结果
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
        elif "pass_rate" in result and "pass_count" in result:
            # HighlightsContinuity 类型结果
            total = result.get("total_count", 0)
            pass_count = result.get("pass_count", 0)
            fail_count = result.get("fail_count", 0)
            pass_rate = result.get("pass_rate", 0)

            print(f"评测样本: {total} 条")
            print(f"\n通过统计:")
            print(f"  通过: {pass_count} 条")
            print(f"  失败: {fail_count} 条")
            print(f"  通过率: {pass_rate:.1f}%")

            # 打印失败原因分布
            failure_breakdown = result.get("failure_breakdown", {})
            if failure_breakdown:
                print(f"\n失败原因分布:")
                for reason, count in failure_breakdown.items():
                    print(f"  {reason}: {count} 条")

        elif "avg_score" in result:
            # LLM Judge 型结果
            total = result.get("total_count", 0)
            avg_score = result.get("avg_score", 0)
            pass_rate = result.get("pass_rate", 0)
            threshold = result.get("threshold", 0)
            min_score = result.get("min_score", 0)
            max_score = result.get("max_score", 0)
            passed = result.get("passed_count", 0)
            failed = result.get("failed_count", 0)

            print(f"评测样本: {total} 条")
            print(f"\n评分统计:")
            print(f"  平均分: {avg_score:.2f} (范围: {min_score}-{max_score})")
            print(f"  及格线: {threshold}")
            print(f"  通过率: {pass_rate:.1f}% ({passed}/{total})")
            print(f"  未通过: {failed} 条")

            # 打印部分评测详情
            results_detail = result.get("results", [])
            if results_detail:
                print(f"\n评测样例 (前3条):")
                for r in results_detail[:3]:
                    status = "✓" if r.get("passed") else "✗"
                    score = r.get("score", 0)
                    reason = r.get("reason", "")
                    output_preview = r.get("output", "")[:50]
                    print(f"  {status} 分数:{score:.0f} | {output_preview}...")
                    print(f"     理由: {reason[:60]}...")
        else:
            # 其他类型结果，直接打印关键字段
            print(f"结果: {result}")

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
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 15px 0;
        }}
        .stat-item {{
            background: #f8f9fa;
            padding: 12px 15px;
            border-radius: 6px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .stat-label {{
            color: #666;
            font-size: 14px;
        }}
        .stat-value {{
            font-weight: 600;
            color: #333;
            font-size: 14px;
        }}
        .detail-table {{
            margin-top: 15px;
            font-size: 13px;
        }}
        .detail-table th {{
            background: #e9ecef;
            font-size: 12px;
        }}
        .detail-table td {{
            padding: 10px;
        }}
        .detail-table .passed {{
            background: #e8f5e9;
        }}
        .detail-table .failed {{
            background: #ffebee;
        }}
        .detail-table .preview {{
            max-width: 300px;
            word-break: break-all;
            color: #555;
        }}
        .detail-table .reason {{
            max-width: 250px;
            color: #666;
        }}
        h4 {{
            margin: 20px 0 10px 0;
            color: #555;
            font-size: 14px;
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

            html_content += f"""
    <div class="metric-card">
        <div class="metric-title">{name}</div>
        <div class="metric-desc">{desc}</div>
"""

            # 判断结果类型并生成对应的HTML
            if "distribution" in metric:
                # 分布型结果（LengthDistribution）
                html_content += self._generate_distribution_html(metric, config)
            elif "avg_score" in metric:
                # LLM Judge 类型结果
                html_content += self._generate_llm_judge_html(metric)
            elif "pass_rate" in metric and "pass_count" in metric:
                # HighlightsContinuity 类型结果
                html_content += self._generate_continuity_html(metric)
            else:
                # 其他类型，显示原始JSON
                html_content += f"""
        <div class="info">
            <pre>{json.dumps(metric, ensure_ascii=False, indent=2)}</pre>
        </div>
"""

            html_content += "    </div>\n"

        html_content += """
</body>
</html>
"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    def _generate_distribution_html(self, metric: Dict[str, Any], config: Dict[str, Any]) -> str:
        """生成分布型结果的HTML"""
        distribution = metric.get("distribution", {})
        distribution_pct = metric.get("distribution_pct", {})
        labels = config.get("params", {}).get("range_labels", list(distribution.keys()))
        total = metric.get("total_count", 0)

        html = f"""
        <p><strong>总计:</strong> {total} 条</p>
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
            html += f"""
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
        html += """
            </tbody>
        </table>
"""
        return html

    def _generate_llm_judge_html(self, metric: Dict[str, Any]) -> str:
        """生成LLM Judge类型结果的HTML"""
        total = metric.get("total_count", 0)
        avg_score = metric.get("avg_score", 0)
        pass_rate = metric.get("pass_rate", 0)
        threshold = metric.get("threshold", 0)
        min_score = metric.get("min_score", 0)
        max_score = metric.get("max_score", 0)
        passed = metric.get("passed_count", 0)
        failed = metric.get("failed_count", 0)

        html = f"""
        <div class="stats-grid">
            <div class="stat-item">
                <span class="stat-label">评测样本:</span>
                <span class="stat-value">{total} 条</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">平均分:</span>
                <span class="stat-value">{avg_score:.2f} (范围: {min_score}-{max_score})</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">及格线:</span>
                <span class="stat-value">{threshold}</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">通过率:</span>
                <span class="stat-value" style="color: {'#4CAF50' if pass_rate >= 80 else '#FF9800' if pass_rate >= 60 else '#f44336'}">{pass_rate:.1f}% ({passed}/{total})</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">未通过:</span>
                <span class="stat-value" style="color: #f44336">{failed} 条</span>
            </div>
        </div>
"""
        # 添加评测样例 - 随机采样5个good case和5个bad case
        results_detail = metric.get("results", [])
        if results_detail:
            # 分离good cases和bad cases
            good_cases = [r for r in results_detail if r.get("passed")]
            bad_cases = [r for r in results_detail if not r.get("passed")]

            # 随机采样，最多5个
            sampled_good = random.sample(good_cases, min(5, len(good_cases))) if good_cases else []
            sampled_bad = random.sample(bad_cases, min(5, len(bad_cases))) if bad_cases else []

            # 合并并按原始顺序排列（通过index）
            sampled_cases = sampled_good + sampled_bad
            sampled_cases.sort(key=lambda x: x.get("index", 0))

            if sampled_cases:
                html += f"""
        <h4>评测样例 (Good: {len(sampled_good)}/{len(good_cases)}, Bad: {len(sampled_bad)}/{len(bad_cases)})</h4>
        <table class="detail-table">
            <thead>
                <tr>
                    <th>状态</th>
                    <th>分数</th>
                    <th>输出预览</th>
                    <th>理由</th>
                </tr>
            </thead>
            <tbody>
"""
                for r in sampled_cases:
                    status = "✓" if r.get("passed") else "✗"
                    score = r.get("score", 0)
                    output_preview = r.get("output", "")[:80] + "..." if len(r.get("output", "")) > 80 else r.get("output", "")
                    reason = r.get("reason", "")[:100] + "..." if len(r.get("reason", "")) > 100 else r.get("reason", "")
                    html += f"""
                <tr class="{'passed' if r.get('passed') else 'failed'}">
                    <td>{status}</td>
                    <td>{score:.0f}</td>
                    <td class="preview">{output_preview}</td>
                    <td class="reason">{reason}</td>
                </tr>
"""
                html += """
            </tbody>
        </table>
"""
        return html

    def _generate_continuity_html(self, metric: Dict[str, Any]) -> str:
        """生成HighlightsContinuity类型结果的HTML"""
        total = metric.get("total_count", 0)
        pass_count = metric.get("pass_count", 0)
        fail_count = metric.get("fail_count", 0)
        pass_rate = metric.get("pass_rate", 0)
        failure_breakdown = metric.get("failure_breakdown", {})

        html = f"""
        <div class="stats-grid">
            <div class="stat-item">
                <span class="stat-label">评测样本:</span>
                <span class="stat-value">{total} 条</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">通过:</span>
                <span class="stat-value" style="color: #4CAF50">{pass_count} 条</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">失败:</span>
                <span class="stat-value" style="color: #f44336">{fail_count} 条</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">通过率:</span>
                <span class="stat-value" style="color: {'#4CAF50' if pass_rate >= 80 else '#FF9800' if pass_rate >= 60 else '#f44336'}">{pass_rate:.2f}%</span>
            </div>
        </div>
"""
        if failure_breakdown:
            html += """
        <h4>失败原因分布</h4>
        <table>
            <thead>
                <tr>
                    <th>原因</th>
                    <th>数量</th>
                </tr>
            </thead>
            <tbody>
"""
            for reason, count in failure_breakdown.items():
                html += f"""
                <tr>
                    <td>{reason}</td>
                    <td class="count">{count}</td>
                </tr>
"""
            html += """
            </tbody>
        </table>
"""
        # 添加 bad cases 展示
        results_detail = metric.get("results", [])
        bad_cases = [r for r in results_detail if not r.get("passed")]

        if bad_cases:
            # 随机采样，最多5个
            sampled_bad = random.sample(bad_cases, min(5, len(bad_cases)))
            sampled_bad.sort(key=lambda x: x.get("index", 0))

            html += f"""
        <h4>Bad Cases 样例 (展示 {len(sampled_bad)}/{len(bad_cases)} 条)</h4>
        <table class="detail-table">
            <thead>
                <tr>
                    <th>索引</th>
                    <th>文本</th>
                    <th>Highlights</th>
                    <th>失败原因</th>
                </tr>
            </thead>
            <tbody>
"""
            for r in sampled_bad:
                text = r.get("text", "")[:100] + "..." if len(r.get("text", "")) > 100 else r.get("text", "")
                highlights = r.get("highlights", [])
                highlights_str = str(highlights)[:80] + "..." if len(str(highlights)) > 80 else str(highlights)
                failure_reasons = ", ".join(r.get("failure_reasons", []))
                html += f"""
                <tr class="failed">
                    <td>#{r.get('index', 'N/A')}</td>
                    <td class="preview">{text}</td>
                    <td class="preview">{highlights_str}</td>
                    <td class="reason">{failure_reasons}</td>
                </tr>
"""
            html += """
            </tbody>
        </table>
"""
        return html


def main():
    """主入口"""
    parser = argparse.ArgumentParser(description="模型评测工具 - 所有配置从 config.yaml 读取")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="任务名称（对应 evaluate/tasks/ 下的目录名）",
    )
    parser.add_argument(
        "--from-json",
        type=str,
        dest="json_file",
        help="从已有的 JSON 结果文件生成 HTML 报告（不再重新运行评测）",
    )

    args = parser.parse_args()

    # 创建评测器
    evaluator = TaskEvaluator(args.task)

    # 加载配置（从 task_dir/config.yaml）
    evaluator.load_config()

    # 如果从 JSON 文件生成报告模式
    if args.json_file:
        json_path = Path(args.json_file)
        if not json_path.exists():
            print(f"❌ JSON 文件不存在: {json_path}")
            return

        # 读取 JSON 结果
        with open(json_path, "r", encoding="utf-8") as f:
            results = json.load(f)

        # 确定输出目录
        output_config = evaluator.config.get("output", {})
        output_dir = evaluator.task_dir / output_config.get("dir", "results")
        output_dir.mkdir(parents=True, exist_ok=True)

        # 生成 HTML 报告
        html_path = output_dir / f"{json_path.stem}.html"
        evaluator._generate_html_report(results, html_path)
        print(f"✅ HTML 报告已生成: {html_path}")
        return results

    # 加载适配器
    evaluator.load_adapter()

    # 执行评测
    results = evaluator.run()

    return results


if __name__ == "__main__":
    main()
