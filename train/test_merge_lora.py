#!/usr/bin/env python3
"""
LoRA 合并前后模型对比测试脚本

对比测试合并前的 (基础模型+LoRA) 和合并后的模型输出是否一致。

使用方法:
    python test_merge_lora.py --base_model /path/to/base_model --lora_model /path/to/lora --merged_model /path/to/merged

示例:
    python test_merge_lora.py \
        --base_model /apps/dat/file/llm/model/Qwen3-0.6B/v2 \
        --lora_model /home/llms/code/llm-train-eval/train/tasks/chat/output/qwen3-0.6b \
        --merged_model /home/llms/code/llm-train-eval/train/tasks/chat/output/qwen3-0.6b/merged
"""

import argparse
import logging
import os
import sys

import torch
from model_utils import get_torch_dtype, load_tokenizer
from peft import PeftModel
from transformers import AutoModelForCausalLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# 默认测试用例
DEFAULT_TEST_CASES = [
    "你好，请介绍一下自己。",
    "什么是机器学习？",
    "请用一句话总结深度学习。",
    "1+1等于多少？",
]


def parse_args():
    parser = argparse.ArgumentParser(description="测试 LoRA 合并前后模型输出一致性")
    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="基础模型路径",
    )
    parser.add_argument(
        "--lora_model",
        type=str,
        required=True,
        help="LoRA 模型路径（训练输出目录）",
    )
    parser.add_argument(
        "--merged_model",
        type=str,
        required=True,
        help="合并后模型路径",
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default=None,
        help="测试用例文件（每行一个测试输入，默认使用内置测试用例）",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="生成文本的最大长度（默认: 128）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="采样温度，0表示贪婪解码（默认: 0）",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="模型数据类型（默认: bfloat16）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="运行设备（默认: cuda 或 cpu）",
    )
    parser.add_argument(
        "--compare_embeddings",
        action="store_true",
        help="是否对比模型中间层输出（更严格的一致性检查）",
    )
    return parser.parse_args()


def load_test_cases(test_file: str | None) -> list[str]:
    """加载测试用例"""
    if test_file is None:
        return DEFAULT_TEST_CASES

    if not os.path.exists(test_file):
        logging.warning(f"测试文件不存在: {test_file}，使用默认测试用例")
        return DEFAULT_TEST_CASES

    with open(test_file, "r", encoding="utf-8") as f:
        cases = [line.strip() for line in f if line.strip()]
    return cases


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_length: int = 128,
    temperature: float = 0.0,
    device: str = "cuda",
) -> str:
    """使用模型生成文本"""
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        if temperature == 0.0:
            # 贪婪解码
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        else:
            # 采样解码
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

    # 只返回生成的部分（去掉输入 prompt）
    generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def get_hidden_states(model, tokenizer, text: str, device: str = "cuda") -> torch.Tensor:
    """获取模型的最后一层 hidden states 用于对比"""
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        # 返回最后一层的 hidden states
        return outputs.hidden_states[-1]


def compare_outputs(
    output1: str,
    output2: str,
    hidden1: torch.Tensor | None = None,
    hidden2: torch.Tensor | None = None,
) -> dict:
    """对比两个模型的输出"""
    result = {
        "text_match": output1 == output2,
        "text_similarity": None,
    }

    # 文本完全一致
    if output1 == output2:
        result["text_similarity"] = 1.0
    else:
        # 简单计算字符级相似度
        import difflib

        result["text_similarity"] = difflib.SequenceMatcher(None, output1, output2).ratio()

    # 如果提供了 hidden states，对比它们
    if hidden1 is not None and hidden2 is not None:
        # 确保形状相同
        if hidden1.shape == hidden2.shape:
            # 计算余弦相似度
            cos_sim = torch.nn.functional.cosine_similarity(hidden1.flatten(), hidden2.flatten(), dim=0)
            result["embedding_similarity"] = cos_sim.item()
            # 计算最大绝对误差
            result["max_abs_diff"] = torch.max(torch.abs(hidden1 - hidden2)).item()
        else:
            result["embedding_similarity"] = None
            result["max_abs_diff"] = None

    return result


def main():
    args = parse_args()

    # 加载测试用例
    test_cases = load_test_cases(args.test_file)
    logging.info(f"加载了 {len(test_cases)} 个测试用例")

    dtype = get_torch_dtype(args.dtype)
    device = args.device

    # ========== 加载合并前的模型 (基础模型 + LoRA) ==========
    logging.info("=" * 60)
    logging.info("加载合并前模型 (基础模型 + LoRA)")
    logging.info("=" * 60)

    tokenizer_before = load_tokenizer(args.lora_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=device,
    )
    model_before = PeftModel.from_pretrained(base_model, args.lora_model)
    model_before.eval()

    logging.info(f"合并前模型加载完成: {model_before.__class__.__name__}")

    # ========== 加载合并后的模型 ==========
    logging.info("=" * 60)
    logging.info("加载合并后模型")
    logging.info("=" * 60)

    tokenizer_after = load_tokenizer(args.merged_model)
    model_after = AutoModelForCausalLM.from_pretrained(
        args.merged_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=device,
    )
    model_after.eval()

    logging.info(f"合并后模型加载完成: {model_after.__class__.__name__}")

    # ========== 对比分词器 ==========
    logging.info("=" * 60)
    logging.info("检查分词器一致性")
    logging.info("=" * 60)

    vocab_match = tokenizer_before.get_vocab() == tokenizer_after.get_vocab()
    logging.info(f"词表是否一致: {vocab_match}")

    if not vocab_match:
        logging.warning("警告：两个模型的分词器词表不一致，可能影响对比结果")

    # ========== 运行测试 ==========
    logging.info("=" * 60)
    logging.info("开始对比测试")
    logging.info("=" * 60)

    all_text_match = True
    results = []

    for i, test_input in enumerate(test_cases, 1):
        logging.info(f"\n测试用例 {i}/{len(test_cases)}: {test_input[:50]}...")

        # 合并前生成
        output_before = generate_text(
            model_before,
            tokenizer_before,
            test_input,
            max_length=args.max_length,
            temperature=args.temperature,
            device=device,
        )

        # 合并后生成
        output_after = generate_text(
            model_after,
            tokenizer_after,
            test_input,
            max_length=args.max_length,
            temperature=args.temperature,
            device=device,
        )

        # 获取 hidden states（如果需要）
        hidden_before = None
        hidden_after = None
        if args.compare_embeddings:
            hidden_before = get_hidden_states(model_before, tokenizer_before, test_input, device)
            hidden_after = get_hidden_states(model_after, tokenizer_after, test_input, device)

        # 对比结果
        comparison = compare_outputs(output_before, output_after, hidden_before, hidden_after)
        results.append(
            {
                "input": test_input,
                "output_before": output_before,
                "output_after": output_after,
                **comparison,
            }
        )

        # 打印结果
        match_status = "✓ 匹配" if comparison["text_match"] else "✗ 不匹配"
        logging.info(f"  结果: {match_status}")
        logging.info(f"  相似度: {comparison['text_similarity']:.4f}")

        if not comparison["text_match"]:
            all_text_match = False
            logging.info(f"  合并前输出: {output_before[:100]}...")
            logging.info(f"  合并后输出: {output_after[:100]}...")

        if args.compare_embeddings and "embedding_similarity" in comparison:
            logging.info(f"  Embedding 相似度: {comparison['embedding_similarity']:.6f}")
            logging.info(f"  最大绝对误差: {comparison['max_abs_diff']:.6e}")

    # ========== 汇总结果 ==========
    logging.info("\n" + "=" * 60)
    logging.info("测试汇总")
    logging.info("=" * 60)

    total = len(results)
    text_matches = sum(1 for r in results if r["text_match"])
    avg_similarity = sum(r["text_similarity"] for r in results) / total

    logging.info(f"总测试数: {total}")
    logging.info(f"文本完全匹配: {text_matches}/{total}")
    logging.info(f"平均文本相似度: {avg_similarity:.4f}")

    if args.compare_embeddings:
        embedding_sims = [r["embedding_similarity"] for r in results if "embedding_similarity" in r]
        if embedding_sims:
            avg_emb_sim = sum(embedding_sims) / len(embedding_sims)
            logging.info(f"平均 Embedding 相似度: {avg_emb_sim:.6f}")

    # 最终结论
    logging.info("\n" + "=" * 60)
    if all_text_match:
        logging.info("✓ 测试通过：合并前后模型输出完全一致")
    else:
        logging.warning("✗ 测试警告：部分测试用例输出不一致")
        logging.info("  注意：微小的差异可能是由于浮点精度导致的，属正常现象")
        logging.info(f"  建议检查相似度是否 > 0.99 来判断是否可接受")

    logging.info("=" * 60)

    return 0 if all_text_match else 1


if __name__ == "__main__":
    sys.exit(main())
