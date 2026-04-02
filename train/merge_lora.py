#!/usr/bin/env python3
"""
LoRA 权重合并脚本

在训练完成后，将 LoRA 权重合并到基础模型中。
注意：此脚本应在非分布式环境下运行（单卡或 CPU）。

使用方法:
    python merge_lora.py --base_model /path/to/base_model --lora_model /path/to/lora --output /path/to/output
"""

import argparse
import logging
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def parse_args():
    parser = argparse.ArgumentParser(description="合并 LoRA 权重到基础模型")
    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="基础模型路径（如 /apps/dat/file/llm/model/Qwen3-32B）",
    )
    parser.add_argument(
        "--lora_model",
        type=str,
        required=True,
        help="LoRA 模型路径（训练输出目录，包含 adapter_model.safetensors）",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="合并后模型的输出目录",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="模型数据类型（默认: bfloat16）",
    )
    parser.add_argument(
        "--device_map",
        type=str,
        default="auto",
        help="设备映射策略（默认: auto，可设为 cpu 或 cuda:0 等）",
    )
    return parser.parse_args()


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """获取 torch dtype"""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return dtype_map[dtype_str]


def main():
    args = parse_args()

    # 检查是否在分布式环境中运行
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        logging.error("此脚本不应在分布式环境中运行（torchrun）。")
        logging.error("请直接运行: python merge_lora.py --base_model ... --lora_model ... --output ...")
        sys.exit(1)

    # 检查路径是否存在
    if not os.path.exists(args.base_model):
        logging.error(f"基础模型路径不存在: {args.base_model}")
        sys.exit(1)
    if not os.path.exists(args.lora_model):
        logging.error(f"LoRA 模型路径不存在: {args.lora_model}")
        sys.exit(1)

    # 检查 LoRA 适配器文件是否存在
    adapter_file = os.path.join(args.lora_model, "adapter_model.safetensors")
    adapter_bin_file = os.path.join(args.lora_model, "adapter_model.bin")
    if not os.path.exists(adapter_file) and not os.path.exists(adapter_bin_file):
        logging.error(f"LoRA 适配器文件不存在（检查 {args.lora_model}/adapter_model.safetensors）")
        sys.exit(1)

    logging.info(f"基础模型: {args.base_model}")
    logging.info(f"LoRA 模型: {args.lora_model}")
    logging.info(f"输出目录: {args.output}")
    logging.info(f"数据类型: {args.dtype}")

    dtype = get_torch_dtype(args.dtype)

    # 加载分词器
    logging.info("加载分词器...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.lora_model,
            trust_remote_code=True,
        )
    except Exception:
        # 如果 LoRA 目录没有分词器，从基础模型加载
        tokenizer = AutoTokenizer.from_pretrained(
            args.base_model,
            trust_remote_code=True,
        )

    # 加载基础模型
    logging.info("加载基础模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=args.device_map,
    )
    logging.info(f"基础模型加载完成: {base_model.__class__.__name__}")

    # 加载 LoRA 权重
    logging.info("加载 LoRA 权重...")
    model = PeftModel.from_pretrained(base_model, args.lora_model)

    # 合并权重
    logging.info("合并 LoRA 权重到基础模型...")
    model = model.merge_and_unload()

    # 保存合并后的模型
    logging.info(f"保存合并后的模型到: {args.output}")
    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    logging.info("合并完成！")
    logging.info(f"合并后的模型已保存到: {args.output}")


if __name__ == "__main__":
    main()
