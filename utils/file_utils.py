"""
文件工具模块
提供文件读写相关的通用函数
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Union


def load_jsonl(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    加载 JSONL 文件

    Args:
        file_path: JSONL 文件路径

    Returns:
        包含所有 JSON 对象的列表

    Example:
        >>> records = load_jsonl("data/users.jsonl")
        >>> print(len(records))
    """
    records = []
    path = Path(file_path)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def save_jsonl(file_path: Union[str, Path], records: List[Dict[str, Any]], ensure_ascii: bool = False) -> None:
    """
    保存数据到 JSONL 文件

    Args:
        file_path: 输出文件路径
        records: 要保存的记录列表
        ensure_ascii: 是否对非 ASCII 字符转义，默认 False 保留中文

    Example:
        >>> save_jsonl("output/data.jsonl", [{"name": "test"}])
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=ensure_ascii) + "\n")
