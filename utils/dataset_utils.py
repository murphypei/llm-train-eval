#!/usr/bin/env python3
"""下载 Alpaca 数据集并保存为 JSONL 格式."""

import json
from pathlib import Path

from datasets import load_dataset


def download_hf_dataset_and_save(dataset_name, max_samples: int = -1) -> None:
    """从 Hugging Face 下载 tatsu-lab/alpaca 数据集并保存为 JSONL.

    Args:
        output_path: 输出 JSONL 文件路径
        max_samples: 最大保存样本数，None 表示保存全部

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


if __name__ == "__main__":
    download_hf_dataset_and_save("tatsu-lab/alpaca", 1000)
