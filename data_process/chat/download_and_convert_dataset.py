#!/usr/bin/env python3
"""下载并转换 Hugging Face 数据集为训练可用的 JSONL 格式.

使用示例:
    from tools.download_hf_dataset import download_sharegpt_chinese
    download_sharegpt_chinese(output_path="./data/sharegpt.jsonl", max_samples=10000)
"""

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm


def _save_jsonl(data: list[dict[str, Any]], output_path: Path) -> None:
    """将数据保存为 JSONL 格式."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def download_sharegpt_chinese(
    output_path: str,
    max_samples: int = -1,
) -> Path:
    """下载 FreedomIntelligence/sharegpt-chinese 并转换为对话格式.

    输出格式: {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

    Args:
        output_path: 输出文件路径
        max_samples: 最大样本数，-1 表示全部

    Returns:
        输出文件的 Path 对象
    """
    dataset_name = "FreedomIntelligence/sharegpt-chinese"
    print(f"正在下载 {dataset_name}...")

    dataset = load_dataset(dataset_name, split="train")
    total = len(dataset)
    print(f"下载完成，共 {total} 条对话")

    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, total)))
        print(f"将处理前 {len(dataset)} 条记录")

    converted = []
    skipped = 0

    for item in tqdm(dataset, desc="转换数据"):
        # sharegpt-chinese 使用 conversations 字段，每条包含 from 和 value
        conversations = item.get("conversations", [])

        if not conversations or len(conversations) < 2:
            skipped += 1
            continue

        messages = []
        valid = True

        i = 0
        while i < len(conversations):
            turn = conversations[i]
            from_role = turn.get("from", "")
            value = turn.get("value", "").strip()

            # 期望 human 后面跟着 gpt
            if from_role == "human":
                if i + 1 >= len(conversations):
                    valid = False
                    break
                next_turn = conversations[i + 1]
                if next_turn.get("from") != "gpt":
                    valid = False
                    break
                gpt_value = next_turn.get("value", "").strip()

                if not value or not gpt_value:
                    valid = False
                    break

                messages.append({"role": "user", "content": value})
                messages.append({"role": "assistant", "content": gpt_value})
                i += 2
            else:
                # 如果不是从 human 开始，跳过这条
                valid = False
                break

        if not valid or len(messages) < 2:
            skipped += 1
            continue

        converted.append({"messages": messages})

    output_file = Path(output_path)
    _save_jsonl(converted, output_file)

    print(f"\n转换完成: {len(converted)} 条，跳过: {skipped} 条")
    print(f"已保存到: {output_file.absolute()}")

    return output_file


def download_belle_3_5m_cn(
    output_path: str,
    max_samples: int = -1,
) -> Path:
    """下载 BelleGroup/train_3.5M_CN 并转换为对话格式.

    输出格式: {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

    Args:
        output_path: 输出文件路径
        max_samples: 最大样本数，-1 表示全部

    Returns:
        输出文件的 Path 对象
    """
    dataset_name = "BelleGroup/train_3.5M_CN"
    print(f"正在下载 {dataset_name}...")

    dataset = load_dataset(dataset_name, split="train")
    total = len(dataset)
    print(f"下载完成，共 {total} 条指令")

    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, total)))
        print(f"将处理前 {len(dataset)} 条记录")

    converted = []
    skipped = 0

    for item in tqdm(dataset, desc="转换数据"):
        conversations = item.get("conversations", [])

        if not conversations or len(conversations) < 2:
            skipped += 1
            continue

        messages = []
        valid = True

        i = 0
        while i < len(conversations):
            turn = conversations[i]
            from_role = turn.get("from", "")
            value = turn.get("value", "").strip()

            if from_role == "human":
                if i + 1 >= len(conversations):
                    valid = False
                    break
                next_turn = conversations[i + 1]
                if next_turn.get("from") != "assistant":
                    valid = False
                    break
                assistant_value = next_turn.get("value", "").strip()

                if not value or not assistant_value:
                    valid = False
                    break

                messages.append({"role": "user", "content": value})
                messages.append({"role": "assistant", "content": assistant_value})
                i += 2
            else:
                valid = False
                break

        if not valid or len(messages) < 2:
            skipped += 1
            continue

        converted.append({"messages": messages})

    output_file = Path(output_path)
    _save_jsonl(converted, output_file)

    print(f"\n转换完成: {len(converted)} 条，跳过: {skipped} 条")
    print(f"已保存到: {output_file.absolute()}")

    return output_file


if __name__ == "__main__":
    download_sharegpt_chinese(output_path="./sharegpt_chinese.jsonl", max_samples=10)
    download_belle_3_5m_cn(output_path="./belle_3_5m_cn.jsonl", max_samples=10)
