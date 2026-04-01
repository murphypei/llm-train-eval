#!/usr/bin/env python3
"""下载 HF 数据集并保存为 JSONL 格式."""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from datasets import load_dataset
from tqdm import tqdm


def _get_output_path(dataset_name: str, suffix: str = "") -> Path:
    """生成输出文件路径."""
    path = dataset_name.replace("/", "-")
    if suffix:
        path += f"-{suffix}"
    return Path(path + ".jsonl")


def _limit_samples(dataset, max_samples: int, dataset_len: int):
    """限制样本数量."""
    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, dataset_len)))
        print(f"将处理前 {len(dataset)} 条记录")
    return dataset


def download_hf_dataset_and_save(
    dataset_name: str,
    max_samples: int = -1,
    output_path: Optional[str] = None,
) -> Path:
    """从 Hugging Face 下载数据集并保存为 JSONL.

    Args:
        dataset_name: Hugging Face 数据集名称
        max_samples: 最大保存样本数，-1 表示保存全部
        output_path: 输出文件路径，默认为 {dataset_name}.jsonl

    Returns:
        输出文件的 Path 对象

    Raises:
        ConnectionError: 网络连接失败
        PermissionError: 文件写入权限不足
        OSError: 磁盘空间不足或其他 IO 错误
    """
    print(f"正在从 Hugging Face 下载 {dataset_name} 数据集...")

    try:
        dataset = load_dataset(dataset_name, split="train")
    except Exception as e:
        raise ConnectionError(f"下载数据集失败: {e}") from e

    dataset_len = len(dataset)
    print(f"下载完成，共 {dataset_len} 条记录")
    print(f"列名: {list(dataset.column_names)}")

    dataset = _limit_samples(dataset, max_samples, dataset_len)

    if output_path is None:
        output_file = _get_output_path(dataset_name)
    else:
        output_file = Path(output_path)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            for item in tqdm(dataset, desc="保存数据", total=len(dataset)):
                json_line = json.dumps(item, ensure_ascii=False)
                f.write(json_line + "\n")
    except PermissionError as e:
        raise PermissionError(f"无法写入文件 {output_file}: {e}") from e
    except OSError as e:
        raise OSError(f"写入文件失败 {output_file}: {e}") from e

    print(f"已保存到: {output_file.absolute()}")
    print(f"文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")

    return output_file


def download_lccc_for_chat(
    dataset_name: str = "thu-coai/lccc",
    output_path: Optional[str] = None,
    max_samples: int = -1,
) -> Path:
    """下载 LCCC 对话数据集并转换为对话格式 JSONL.

    Args:
        dataset_name: Hugging Face 数据集名称
        output_path: 输出文件路径，默认为 {dataset_name}-chat.jsonl
        max_samples: 最大保存样本数，-1 表示保存全部

    Returns:
        输出文件的 Path 对象

    Raises:
        ConnectionError: 网络连接失败
        PermissionError: 文件写入权限不足
        OSError: 磁盘空间不足或其他 IO 错误
    """
    CONTENT_FIELD = "content"
    ROLE_USER = "user"
    ROLE_ASSISTANT = "assistant"

    print(f"正在从 Hugging Face 下载 {dataset_name} 数据集...")

    try:
        dataset = load_dataset(
            dataset_name, split="train", trust_remote_code=True
        )
    except Exception as e:
        raise ConnectionError(f"下载数据集失败: {e}") from e

    dataset_len = len(dataset)
    print(f"下载完成，共 {dataset_len} 条对话")

    dataset = _limit_samples(dataset, max_samples, dataset_len)

    if output_path is None:
        output_file = _get_output_path(dataset_name, suffix="chat")
    else:
        output_file = Path(output_path)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    converted_count = 0
    skipped_count = 0

    def _convert_item(item) -> Optional[dict]:
        """将 LCCC 数据项转换为 chat 格式."""
        nonlocal skipped_count

        content = item.get(CONTENT_FIELD, [])
        if not content or len(content) < 2:
            skipped_count += 1
            return None

        messages = [
            {"role": ROLE_USER if i % 2 == 0 else ROLE_ASSISTANT, "content": text.strip()}
            for i, text in enumerate(content)
        ]

        if len(messages) < 2 or messages[0]["role"] != ROLE_USER:
            skipped_count += 1
            return None

        return {"messages": messages}

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            for item in tqdm(dataset, desc="转换数据", total=len(dataset)):
                result = _convert_item(item)
                if result:
                    json_line = json.dumps(result, ensure_ascii=False)
                    f.write(json_line + "\n")
                    converted_count += 1
    except PermissionError as e:
        raise PermissionError(f"无法写入文件 {output_file}: {e}") from e
    except OSError as e:
        raise OSError(f"写入文件失败 {output_file}: {e}") from e

    print(f"转换完成：")
    print(f"  - 成功转换: {converted_count} 条")
    print(f"  - 跳过无效: {skipped_count} 条")
    print(f"已保存到: {output_file.absolute()}")
    print(f"文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")

    return output_file


def main():
    """命令行入口."""
    parser = argparse.ArgumentParser(
        description="下载 Hugging Face 数据集并保存为 JSONL 格式"
    )
    parser.add_argument(
        "dataset",
        type=str,
        help="Hugging Face 数据集名称，例如 'tatsu-lab/alpaca' 或 'thu-coai/lccc'",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="输出文件路径（默认: 根据数据集名称自动生成）",
    )
    parser.add_argument(
        "-n", "--max-samples",
        type=int,
        default=-1,
        help="最大下载样本数，-1 表示全部（默认: -1）",
    )
    parser.add_argument(
        "--chat-format",
        action="store_true",
        help="转换为对话格式（适用于 LCCC 等对话数据集）",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="允许执行数据集中的远程代码",
    )

    args = parser.parse_args()

    try:
        if args.chat_format:
            download_lccc_for_chat(
                dataset_name=args.dataset,
                output_path=args.output,
                max_samples=args.max_samples,
            )
        else:
            download_hf_dataset_and_save(
                dataset_name=args.dataset,
                max_samples=args.max_samples,
                output_path=args.output,
            )
    except ConnectionError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
