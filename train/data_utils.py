"""
数据处理模块 - 包含对话模板和数据处理逻辑
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch
import transformers
from config import DataConfig, ModelConfig
from datasets import Dataset, load_dataset, load_from_disk
from torch.nn.utils.rnn import pad_sequence

# ============================================================================
# 对话模板
# ============================================================================


class PromptTemplate:
    """SFT对话模板基类"""

    def format_instruction(self, instruction: str, input_text: str = "") -> str:
        raise NotImplementedError

    def format_conversation(self, messages: List[Dict[str, str]]) -> str:
        raise NotImplementedError


class DeepseekTemplate(PromptTemplate):
    """DeepSeek指令模板"""

    def format_instruction(self, instruction: str, input_text: str = "") -> str:
        if input_text:
            return f"<|User|>{instruction}\n{input_text}<|Assistant|>"
        return f"<|User|>{instruction}<|Assistant|>"

    def format_conversation(self, messages: List[Dict[str, str]]) -> str:
        result = ""
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                result += f"<|User|>{content}"
            elif role == "assistant":
                result += f"<|Assistant|>{content}</s>"
        return result


class Qwen3Template(PromptTemplate):
    """Qwen3对话模板"""

    def format_instruction(self, instruction: str, input_text: str = "") -> str:
        system_prompt = "You are a helpful assistant."
        if input_text:
            user_prompt = f"{instruction}\n{input_text}"
        else:
            user_prompt = instruction
        return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

    def format_conversation(self, messages: List[Dict[str, str]]) -> str:
        result = ""
        system_prompt = ""
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                system_prompt = content
            elif role == "user":
                result += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                result += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        # 组装最终prompt，system在最前面
        if system_prompt:
            return f"<|im_start|>system\n{system_prompt}<|im_end|>\n" + result + "<|im_start|>assistant\n"
        return result + "<|im_start|>assistant\n"


TEMPLATES = {
    "deepseek": DeepseekTemplate,
    "qwen3": Qwen3Template,
}


# ============================================================================
# 数据处理
# ============================================================================

IGNORE_INDEX = -100


@dataclass
class DataCollatorForSupervisedDataset:
    """监督微调的数据整理器"""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))

        # 将列表转换为张量
        input_ids = [torch.tensor(ids, dtype=torch.long) for ids in input_ids]
        labels = [torch.tensor(lbl, dtype=torch.long) for lbl in labels]

        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        # 处理prompt（用于KV cache共享）
        prompt = None
        if "prompt" in instances[0]:
            prompt = instances[0]["prompt"]
            if len(instances) > 1:
                # 验证批次中所有样本有相同的prompt
                assert all(
                    x["prompt"].tolist() == prompt.tolist() for x in instances
                ), "批次混合不同prompt不支持KV cache共享"

        result = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids.ne(self.tokenizer.pad_token_id),
        }
        if prompt is not None:
            result["prompt"] = prompt
        return result


class DataProcessor:
    """数据加载和处理"""

    def __init__(self, config: DataConfig, model_config: ModelConfig, tokenizer):
        self.config = config
        self.model_config = model_config
        self.tokenizer = tokenizer
        self.template = TEMPLATES.get(model_config.sft_type, Qwen3Template)()

    def _get_cache_dir(self) -> str:
        """基于配置hash生成缓存目录"""
        desc = f"""Supervised Dataset

Data file: {self.config.train_path}
SFT type: {self.model_config.sft_type}
Max length: {self.model_config.max_length}
Concat to max length: {self.config.concat_to_max_length}
Share KV cache: {self.config.share_kv_cache}
"""
        desc_hash = hashlib.md5(desc.encode("utf-8")).hexdigest()
        data_name = os.path.basename(self.config.train_path).split(".")[0]
        cache_dir = os.path.join(self.config.cache_dir, data_name, desc_hash)
        return cache_dir

    def _tokenize_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """对单个样本进行分词"""
        # 处理不同数据格式
        if "messages" in example:
            # 对话格式
            prompt_text = self.template.format_conversation(example["messages"])
            output_text = ""
            # 找到最后一条助手消息
            for msg in reversed(example["messages"]):
                if msg.get("role") == "assistant":
                    output_text = msg.get("content", "")
                    break
        elif "instruction" in example:
            # 指令格式
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            output_text = example.get("output", "")
            prompt_text = self.template.format_instruction(instruction, input_text)
        elif "text" in example:
            # 原始文本格式 - 假设已格式化
            full_text = example["text"]
            # 尝试按回复标记分割
            if "### Response:" in full_text:
                parts = full_text.split("### Response:", 1)
                prompt_text = parts[0] + "### Response:\n"
                output_text = parts[1].strip()
            else:
                # 无法确定结构，按原样使用
                prompt_text = ""
                output_text = full_text
        else:
            # 简单的input-output格式
            prompt_text = example.get("input", "")
            output_text = example.get("output", "")

        # 分词
        prompt_tokens = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        output_tokens = self.tokenizer.encode(output_text, add_special_tokens=False)

        # 构建input_ids和labels
        input_ids = prompt_tokens + output_tokens + [self.tokenizer.eos_token_id]
        labels = [IGNORE_INDEX] * len(prompt_tokens) + output_tokens + [self.tokenizer.eos_token_id]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "prompt": prompt_tokens if self.config.share_kv_cache else None,
        }

    def _filter_invalid_sequences(self, dataset: Dataset) -> Dataset:
        """过滤无效序列（空output、全为IGNORE_INDEX的labels等会导致NaN的数据）"""
        original_len = len(dataset)

        def is_valid(example):
            # 检查input_ids非空
            if len(example["input_ids"]) == 0:
                return False
            # 检查labels不全为IGNORE_INDEX（必须有实际训练目标）
            labels = example["labels"]
            if all(l == IGNORE_INDEX for l in labels):
                return False
            # 检查至少有一个非IGNORE_INDEX的label
            if len([l for l in labels if l != IGNORE_INDEX]) == 0:
                return False
            return True

        dataset = dataset.filter(is_valid)
        filtered_len = len(dataset)
        if original_len != filtered_len:
            logging.warning(f"过滤了 {original_len - filtered_len} 条无效序列（空output或无训练目标）")
        return dataset

    def _filter_long_sequences(self, dataset: Dataset) -> Dataset:
        """过滤超过max_length的序列"""
        max_length = self.model_config.max_length
        original_len = len(dataset)
        dataset = dataset.filter(lambda x: len(x["input_ids"]) <= max_length)
        filtered_len = len(dataset)
        if original_len != filtered_len:
            logging.info(f"过滤了{original_len - filtered_len}条超过{max_length}的序列")
        return dataset

    def load_dataset(self, data_path: str) -> Dataset:
        """加载并处理数据集"""
        cache_dir = self._get_cache_dir()
        cache_info_path = os.path.join(cache_dir, "dataset_info.json")

        # 检查缓存是否存在且有效
        if os.path.exists(cache_info_path):
            try:
                logging.info(f"从缓存加载数据集: {cache_dir}")
                dataset = load_from_disk(cache_dir)
                logging.info(f"缓存加载成功，数据集大小: {len(dataset)}")
                return dataset
            except Exception as e:
                logging.warning(f"缓存加载失败: {e}，将重新处理数据")

        logging.info(f"从文件加载数据集: {data_path}")
        os.makedirs(cache_dir, exist_ok=True)

        # 加载原始数据集
        dataset = load_dataset("json", data_files=data_path)["train"]
        logging.info(f"原始数据集大小: {len(dataset)}")

        # 分词
        logging.info("正在对数据集进行分词...")
        dataset = dataset.map(
            self._tokenize_example,
            remove_columns=dataset.column_names,
            num_proc=self.config.preprocessing_num_workers,
            desc="分词中",
        )

        # 过滤无效序列（空output、无训练目标等）
        dataset = self._filter_invalid_sequences(dataset)

        # 过滤长序列
        dataset = self._filter_long_sequences(dataset)

        # 保存处理后的数据到缓存目录
        logging.info(f"保存数据集缓存到: {cache_dir}")
        dataset.save_to_disk(cache_dir)

        # 保存缓存信息
        with open(cache_info_path, "w") as f:
            json.dump({"data_path": data_path, "cache_dir": cache_dir}, f)

        return dataset

    def build_data_module(self) -> Dict[str, Any]:
        """构建训练用的数据模块"""
        train_dataset = self.load_dataset(self.config.train_path)
        eval_dataset = None

        if self.config.eval_path:
            eval_dataset = self.load_dataset(self.config.eval_path)

        data_collator = DataCollatorForSupervisedDataset(tokenizer=self.tokenizer)

        return {
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "data_collator": data_collator,
        }
