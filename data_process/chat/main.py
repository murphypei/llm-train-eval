"""
SFT训练数据生成入口

使用方法:
    python main.py --scenario identity_inquiry --num 10
    python main.py --scenario all --num 30
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from generator import DialogueGenerator


def load_system_prompt() -> str:
    """加载AI小唯的system prompt"""
    prompt_path = Path(__file__).parent / "prompts" / "system_prompt.md"
    return prompt_path.read_text(encoding="utf-8").strip()


def load_user_meta_template() -> str:
    """加载user meta模板"""
    template_path = Path(__file__).parent / "prompts" / "user_meta.txt"
    return template_path.read_text(encoding="utf-8").strip()


def load_personas() -> list[dict]:
    """加载用户画像库（jsonl格式）"""
    persona_path = Path(__file__).parent / "seeds" / "user_personas.jsonl"
    personas = []
    with persona_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                personas.append(json.loads(line))
    return personas


def load_scenarios() -> list[dict]:
    """加载场景配置"""
    scenario_path = Path(__file__).parent / "seeds" / "scenarios.json"
    data = json.loads(scenario_path.read_text(encoding="utf-8"))
    return data["scenarios"]


def get_scenario(scenario_id: str, scenarios: list[dict]) -> Optional[dict]:
    """根据ID获取场景配置"""
    for s in scenarios:
        if s["id"] == scenario_id:
            return s
    return None


def generate_for_scenario(
    scenario: dict,
    system_prompt: str,
    user_meta_template: str,
    personas: list[dict],
    num_conversations: int,
    output_dir: Path,
    max_turns: int,
) -> dict[str, Any]:
    """
    为指定场景生成对话数据
    """
    print(f"\n{'='*60}")
    print(f"场景：{scenario['name']}")
    print(f"描述：{scenario['description']}")
    print(f"种子问题数：{len(scenario['seed_queries'])}")
    print(f"计划生成：{num_conversations} 条对话")
    print(f"{'='*60}\n")

    records = []
    timestamp = datetime.now().strftime("%Y%m%d")

    for idx in range(num_conversations):
        persona = random.choice(personas)
        conversation_id = f"{scenario['id']}_{timestamp}_{idx+1:04d}"

        print(f"[{idx+1}/{num_conversations}]")

        generator = DialogueGenerator(
            system_prompt=system_prompt,
            user_meta_template=user_meta_template,
            persona=persona,
            scenario=scenario,
            max_turns=max_turns,
        )

        record = generator.generate_conversation(conversation_id)
        if record:
            records.append(record)
        print()

    # 保存数据
    output_dir.mkdir(parents=True, exist_ok=True)
    time_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_file = output_dir / f"{scenario['id']}_{time_suffix}.jsonl"

    with data_file.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "scenario": scenario["name"],
        "generated": len(records),
        "total_turns": sum(r["turns"] for r in records),
        "avg_turns": sum(r["turns"] for r in records) / len(records) if records else 0,
        "data_file": str(data_file),
    }

    print(f"场景 [{scenario['name']}] 完成：")
    print(f"  - 成功生成：{stats['generated']} 条对话")
    print(f"  - 总轮次：{stats['total_turns']}")
    print(f"  - 平均轮次：{stats['avg_turns']:.1f}")
    print(f"  - 数据文件：{data_file.name}")

    return stats


def generate_metadata(
    output_dir: Path, system_prompt: str, all_stats: list[dict], scenarios: list[dict], personas: list[dict]
) -> Path:
    """生成元数据文件"""
    metadata = {
        "created_at": datetime.now().isoformat(),
        "total_scenarios": len(scenarios),
        "total_personas": len(personas),
        "system_prompt": system_prompt,
        "scenarios": [{"id": s["id"], "name": s["name"]} for s in scenarios],
        "personas": [{k: v for k, v in p.items() if k != "id"} for p in personas],
        "generation_stats": all_stats,
    }

    time_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    meta_file = output_dir / f"metadata_{time_suffix}.json"

    with meta_file.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return meta_file


def main():
    parser = argparse.ArgumentParser(description="生成SFT训练数据")
    parser.add_argument(
        "--scenario", type=str, default="all", help="场景ID，默认'all'生成所有场景，或指定如'identity_inquiry'"
    )
    parser.add_argument("--num", type=int, default=1, help="每个场景生成的对话数量，默认10")
    parser.add_argument("--output", type=str, default="output", help="输出目录，默认'output/'")
    parser.add_argument("--max-turns", type=int, default=15, help="每轮对话最大轮次，默认5")

    args = parser.parse_args()

    # 加载配置
    print("加载配置...")
    system_prompt = load_system_prompt()
    user_meta_template = load_user_meta_template()
    personas = load_personas()
    scenarios = load_scenarios()
    print(f"  - 系统提示：{len(system_prompt)} 字符")
    print(f"  - 用户画像：{len(personas)} 个")
    print(f"  - 场景配置：{len(scenarios)} 个")

    # 确定要处理的场景
    if args.scenario == "all":
        target_scenarios = scenarios
    else:
        scenario = get_scenario(args.scenario, scenarios)
        if not scenario:
            print(f"错误：未知场景 '{args.scenario}'")
            print(f"可用场景：{', '.join(s['id'] for s in scenarios)}")
            return
        target_scenarios = [scenario]

    # 生成数据
    output_dir = Path(__file__).parent / args.output
    all_stats = []

    for scenario in target_scenarios:
        stats = generate_for_scenario(
            scenario=scenario,
            system_prompt=system_prompt,
            user_meta_template=user_meta_template,
            personas=personas,
            num_conversations=args.num,
            output_dir=output_dir,
            max_turns=args.max_turns,
        )
        all_stats.append(stats)

    # 生成元数据
    meta_file = generate_metadata(
        output_dir=output_dir, system_prompt=system_prompt, all_stats=all_stats, scenarios=scenarios, personas=personas
    )

    # 总统计
    print(f"\n{'='*60}")
    print("生成完成！")
    print(f"{'='*60}")
    print(f"总对话数：{sum(s['generated'] for s in all_stats)}")
    print(f"总轮次数：{sum(s['total_turns'] for s in all_stats)}")
    print(f"元数据文件：{meta_file.name}")


if __name__ == "__main__":
    main()
