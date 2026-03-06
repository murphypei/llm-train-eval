#!/usr/bin/env python3
"""下载 Gutenberg-SFT 数据集并保存为 JSONL 格式."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


class NumpyEncoder(json.JSONEncoder):
    """处理 numpy 类型的 JSON 编码器."""

    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        return super().default(o)


def download_hf_dataset_and_save(output_path: str = "gutenberg_sft.jsonl") -> None:
    """从 Hugging Face 下载数据集并保存为 JSONL."""
    print("正在从 Hugging Face 下载数据集...")

    df = pd.read_parquet("hf://datasets/ConicCat/Gutenberg-SFT/data/train-00000-of-00001.parquet")

    print(f"下载完成，共 {len(df)} 条记录")
    print(f"列名: {list(df.columns)}")

    # 保存为 JSONL
    output_file = Path(output_path)
    with open(output_file, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            json_line = json.dumps(row.to_dict(), ensure_ascii=False, cls=NumpyEncoder)
            f.write(json_line + "\n")

    print(f"已保存到: {output_file.absolute()}")
    print(f"文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    download_hf_dataset_and_save()
