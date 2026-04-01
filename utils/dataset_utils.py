#!/usr/bin/env python3
"""下载 HF 数据集并保存为 JSONL 格式."""

import json
from pathlib import Path

from datasets import load_dataset


def download_hf_dataset_and_save(dataset_name, max_samples: int = -1) -> None:
    """从 Hugging Face 下载数据集并保存为 JSONL.

    Args:
        dataset_name: Hugging Face 数据集名称
        max_samples: 最大保存样本数，-1 表示保存全部

    数据集字段: instruction, input, output, text
    """
    print(f"正在从 Hugging Face 下载 {dataset_name} 数据集...")

    dataset = load_dataset(dataset_name, split="train")

    print(f"下载完成，共 {len(dataset)} 条记录")
    print(f"列名: {list(dataset.column_names)}")

    # 限制样本数
    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"将保存前 {len(dataset)} 条记录")

    # 保存为 JSONL
    output_path = dataset_name.replace("/", "-") + ".jsonl"
    output_file = Path(output_path)
    with open(output_file, "w", encoding="utf-8") as f:
        for item in dataset:
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + "\n")

    print(f"已保存到: {output_file.absolute()}")
    print(f"文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")


def download_lccc_for_chat(dataset_name: str = "thu-coai/lccc", output_path: str = None, max_samples: int = -1) -> str:
    """下载 LCCC 对话数据集并转换为对话格式 JSONL，可直接用于 chat 训练任务.

    Args:
        dataset_name: Hugging Face 数据集名称，默认 thu-coai/lccc
        output_path: 输出 JSONL 文件路径，默认为 lccc-chat.jsonl
        max_samples: 最大保存样本数，-1 表示保存全部

    Returns:
        输出文件的绝对路径

    数据格式（聊天式）:
        {
            "messages": [
                {"role": "user", "content": "第一句对话"},
                {"role": "assistant", "content": "回复"},
                {"role": "user", "content": "继续"},
                {"role": "assistant", "content": "再回复"}
            ]
        }
    """
    print(f"正在从 Hugging Face 下载 {dataset_name} 数据集...")

    # LCCC 数据集包含多个字段，我们主要使用 "content" 字段（对话内容列表）
    dataset = load_dataset(dataset_name, split="train")

    print(f"下载完成，共 {len(dataset)} 条对话")
    print(f"列名: {list(dataset.column_names)}")

    # 限制样本数
    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"将处理前 {len(dataset)} 条对话")

    # 默认输出路径
    if output_path is None:
        output_path = dataset_name.replace("/", "-") + "-chat.jsonl"

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    converted_count = 0
    skipped_count = 0

    with open(output_file, "w", encoding="utf-8") as f:
        for item in dataset:
            # LCCC 数据集中的对话内容在 "content" 字段，是一个字符串列表
            # 格式: ["第一句话", "第二句话", "第三句话", ...]
            content = item.get("content", [])

            # 跳过无效数据
            if not content or len(content) < 2:
                skipped_count += 1
                continue

            # 构建 messages 格式
            messages = []
            for i, text in enumerate(content):
                role = "user" if i % 2 == 0 else "assistant"
                messages.append({"role": role, "content": text.strip()})

            # 确保对话以 assistant 结尾，有用户输入才有训练价值
            if len(messages) < 2 or messages[0]["role"] != "user":
                skipped_count += 1
                continue

            # 写入 JSONL
            json_line = json.dumps({"messages": messages}, ensure_ascii=False)
            f.write(json_line + "\n")
            converted_count += 1

    print(f"转换完成：")
    print(f"  - 成功转换: {converted_count} 条")
    print(f"  - 跳过无效: {skipped_count} 条")
    print(f"已保存到: {output_file.absolute()}")
    print(f"文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")

    return str(output_file.absolute())


if __name__ == "__main__":
    # 下载 tatsu-lab/alpaca 数据集
    download_hf_dataset_and_save("tatsu-lab/alpaca", 1000)

    # 下载 LCCC 对话数据集
    # download_lccc_for_chat("thu-coai/lccc", max_samples=10000)
