"""
展示生成的SFT数据集

使用方法:
    python show_data.py                    # 自动查找最新的数据文件
    python show_data.py --file xxx.jsonl   # 指定数据文件
"""

import json
import argparse
from pathlib import Path


def find_latest_data_file(output_dir: Path) -> Path | None:
    """查找最新的数据文件"""
    jsonl_files = list(output_dir.glob("*.jsonl"))
    if not jsonl_files:
        return None
    # 按修改时间排序
    return max(jsonl_files, key=lambda p: p.stat().st_mtime)


def load_data(data_file: Path) -> list[dict]:
    """加载数据文件"""
    records = []
    with data_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def show_dataset_info(records: list[dict]):
    """展示数据集整体信息"""
    if not records:
        print("数据集为空")
        return

    # 统计信息
    total_convs = len(records)
    total_turns = sum(r["turns"] for r in records)
    avg_turns = total_turns / total_convs if total_convs > 0 else 0

    # 场景分布
    scenarios = {}
    for r in records:
        sid = r.get("scenario_name", "unknown")
        scenarios[sid] = scenarios.get(sid, 0) + 1

    # 用户画像分布
    personas = {}
    for r in records:
        pname = r.get("persona", {}).get("name", "unknown")
        personas[pname] = personas.get(pname, 0) + 1

    print("=" * 80)
    print("📊 数据集统计信息")
    print("=" * 80)
    print(f"总对话数: {total_convs}")
    print(f"总轮次: {total_turns}")
    print(f"平均轮次/对话: {avg_turns:.1f}")
    print()

    print("📁 场景分布:")
    for sid, count in sorted(scenarios.items(), key=lambda x: -x[1]):
        print(f"  - {sid}: {count} 条")
    print()

    print("👤 用户画像分布:")
    for pname, count in sorted(personas.items(), key=lambda x: -x[1]):
        print(f"  - {pname}: {count} 条")
    print()


def show_conversation(record: dict, index: int):
    """展示单个完整对话"""
    print("=" * 80)
    print(f"💬 对话 {index + 1}")
    print("=" * 80)

    # 元信息
    print(f"对话ID: {record.get('conversation_id', 'N/A')}")
    print(f"场景: {record.get('scenario_name', 'N/A')}")
    print(f"轮次: {record.get('turns', 0)}")

    # 用户画像
    persona = record.get("persona", {})
    user_info = f"{persona.get('name', 'N/A')} ({persona.get('age', 'N/A')}岁, {persona.get('occupation', 'N/A')})"
    print(f"用户: {user_info}")
    print("-" * 80)

    # 完整对话内容 - QA 分组展示
    messages = record.get("messages", [])
    turn = 1
    for i in range(0, len(messages), 2):
        user_msg = messages[i]["content"] if i < len(messages) else ""
        assistant_msg = messages[i + 1]["content"] if i + 1 < len(messages) else ""

        print(f"\n-------------------- 第{turn}轮 --------------------")
        print("[USER]")
        print(user_msg)
        print()
        print("[ASSISTANT]")
        print(assistant_msg)

        turn += 1
    print()


def main():
    parser = argparse.ArgumentParser(description="展示生成的SFT数据集")
    parser.add_argument("--file", type=str, default=None, help="指定数据文件路径")
    parser.add_argument("--output-dir", type=str, default="output", help="输出目录，默认'output/'")
    parser.add_argument("--num", type=int, default=3, help="展示的对话数量，默认3")

    args = parser.parse_args()

    # 确定数据文件
    if args.file:
        data_file = Path(args.file)
    else:
        output_dir = Path(__file__).parent / args.output_dir
        data_file = find_latest_data_file(output_dir)

    if not data_file or not data_file.exists():
        print("错误: 未找到数据文件")
        print(f"请确保 {args.output_dir}/ 目录下有 .jsonl 文件，或使用 --file 指定")
        return

    print(f"📂 数据文件: {data_file.name}")
    print(f"📍 完整路径: {data_file}")
    print()

    # 加载数据
    records = load_data(data_file)

    # 展示统计信息
    show_dataset_info(records)

    # 展示指定数量的完整对话
    num_show = min(args.num, len(records))
    print(f"📋 展示前 {num_show} 个完整对话:\n")

    for i in range(num_show):
        show_conversation(records[i], i)

    # 如果有更多数据，提示用户
    if len(records) > num_show:
        print(f"... 还有 {len(records) - num_show} 条对话未展示")
        print(f"使用 --num {len(records)} 可查看全部")


if __name__ == "__main__":
    main()
