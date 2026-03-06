"""
评测模块使用示例

演示如何使用 eval 模块进行引导语文案评测
"""

import json
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from deepeval import evaluate
from deepeval.test_case import LLMTestCase

from eval import (
    LengthMetric,
    FormatMetric,
    HallucinationMetric,
    create_style_metric,
    create_relevance_metric,
    DataLoader,
)
from utils.llm_utils import call_office_deepseek


def generate_copy(sample_data: dict) -> str:
    """生成文案（复用 test_serivce.py 的逻辑）"""
    # 构建 prompt
    system_prompt = """你是电商平台唯品会的智能客服AI小唯..."""

    user_prompt = f"""
## 个性化信息

### 预设问题
{chr(10).join(f"{i+1}. {q}" for i, q in enumerate(sample_data.get("preset_questions", [])))}

### 用户信息
{json.dumps(sample_data.get("user_info", {}), ensure_ascii=False)}

### 其他信息
- 今天日期：{sample_data.get("today_date", "")}
- 今日天气：{sample_data.get("weather", "")}

请生成开场白。
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    result = call_office_deepseek(messages=messages, max_token=256)
    return result.strip() if result else ""


def run_single_evaluation():
    """运行单条评测示例"""
    print("=" * 60)
    print("单条评测示例")
    print("=" * 60)

    # 准备数据
    sample_data = {
        "user_info": {
            "昵称": "MurphyX",
            "城市": "北京",
            "生日": "1990-02-24",
        },
        "today_date": "2026-02-28",
        "weather": "降温",
        "preset_questions": [
            "帮我找: 帮我找一款保暖的羊毛衫。",
            "问优惠: 60-40的优惠券如何使用最划算？",
        ],
    }

    # 生成文案
    generated_text = generate_copy(sample_data)
    print(f"\n生成文案: {generated_text}")
    print(f"字数: {len(generated_text)}")

    # 创建测试用例
    test_case = LLMTestCase(
        input=sample_data,
        actual_output=generated_text,
        context=sample_data.get("preset_questions", []),
    )

    # 定义评测指标
    metrics = [
        LengthMetric(min_length=50, max_length=75),
        FormatMetric(),
        HallucinationMetric(),
        create_style_metric(threshold=0.7),
        create_relevance_metric(threshold=0.7),
    ]

    # 执行评测
    print("\n" + "-" * 60)
    print("评测结果:")
    print("-" * 60)

    for metric in metrics:
        score = metric.measure(test_case)
        status = "✓" if metric.is_successful() else "✗"
        print(f"{status} {metric.__name__}: {score:.2f} - {metric.reason}")


def run_batch_evaluation():
    """运行批量评测示例"""
    print("\n" + "=" * 60)
    print("批量评测示例")
    print("=" * 60)

    # 从 JSON 加载数据
    data_path = Path(__file__).parent.parent / "prompt_engineering" / "guide_copy" / "test_data.json"

    if not data_path.exists():
        print(f"数据文件不存在: {data_path}")
        return

    # 加载测试数据
    test_cases = DataLoader.from_json(
        path=data_path,
        mapping={
            "input": "user_info",              # user_info 作为 input
            "actual_output": "preset_questions.0",  # 这里用预设问题代替（实际应该是生成的文案）
            "context": "preset_questions",      # 预设问题作为 context
        },
    )

    print(f"\n加载了 {len(test_cases)} 条测试数据")

    # 定义评测指标
    metrics = [
        LengthMetric(min_length=10, max_length=100),  # 这里放宽要求，因为测试数据用的是预设问题
        FormatMetric(),
        create_style_metric(threshold=0.6),
    ]

    # 批量评测
    results = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        print_results=True,
    )

    return results


def run_custom_evaluation():
    """
    自定义评测流程

    演示如何：
    1. 从任意数据源加载
    2. 先生成再评测
    3. 自定义指标组合
    """
    print("\n" + "=" * 60)
    print("自定义评测流程")
    print("=" * 60)

    # 加载原始数据
    data_path = Path(__file__).parent.parent / "prompt_engineering" / "guide_copy" / "test_data.json"

    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    print(f"\n加载了 {len(raw_data)} 条原始数据")

    # 生成文案并构建测试用例
    test_cases = []
    for i, item in enumerate(raw_data):
        print(f"  生成样本 {i+1}/{len(raw_data)}...", end=" ")

        # 生成文案
        generated_text = generate_copy(item)

        # 创建测试用例
        test_case = LLMTestCase(
            input=item.get("user_info"),
            actual_output=generated_text,
            context=item.get("preset_questions"),
        )
        test_cases.append(test_case)
        print(f"({len(generated_text)}字)")

    print(f"\n共生成 {len(test_cases)} 条测试用例")

    # 定义评测指标
    metrics = [
        LengthMetric(min_length=50, max_length=75),
        FormatMetric(),
        HallucinationMetric(),
        create_style_metric(threshold=0.7),
        create_relevance_metric(threshold=0.7),
    ]

    # 执行批量评测
    print("\n开始评测...")
    results = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        print_results=True,
        # output_file="evaluation_results.json",  # 可选：保存结果到文件
    )

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="评测示例")
    parser.add_argument(
        "mode",
        choices=["single", "batch", "custom"],
        default="single",
        nargs="?",
        help="运行模式: single(单条), batch(批量), custom(自定义流程)"
    )

    args = parser.parse_args()

    if args.mode == "single":
        run_single_evaluation()
    elif args.mode == "batch":
        run_batch_evaluation()
    else:
        run_custom_evaluation()
