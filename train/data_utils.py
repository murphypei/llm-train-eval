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
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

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

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids.ne(self.tokenizer.pad_token_id),
        }


class DataProcessor:
    """数据加载和处理"""

    def __init__(self, config: DataConfig, model_config: ModelConfig, tokenizer):
        self.config = config
        self.model_config = model_config
        self.tokenizer = tokenizer
        self.template = TEMPLATES.get(model_config.sft_type, Qwen3Template)()

    def _get_cache_dir(self, data_path: str) -> str:
        """基于配置生成可读缓存目录"""
        data_name = os.path.basename(data_path).split(".")[0]
        # 使用可读的参数组合 + 短hash确保唯一性
        multi_turn_flag = "mt" if self.config.multi_turn_training else "st"
        param_str = f"{self.model_config.sft_type}_len{self.model_config.max_length}_{multi_turn_flag}"
        desc_hash = hashlib.md5(param_str.encode("utf-8")).hexdigest()[:8]
        cache_dir = os.path.join(
            self.config.cache_dir, f"{data_name}_{param_str}_{desc_hash}"
        )
        return cache_dir

    def _tokenize_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """对单个样本进行分词"""
        max_length = self.model_config.max_length

        # 处理不同数据格式
        if "messages" in example:
            # 对话格式
            if self.config.multi_turn_training:
                # 多轮训练模式：所有assistant回复都参与训练
                return self._tokenize_multi_turn(example["messages"], max_length)
            else:
                # 单轮训练模式（默认）：只训练最后一条assistant回复
                prompt_text = self.template.format_conversation(example["messages"])
                output_text = ""
                for msg in reversed(example["messages"]):
                    if msg.get("role") == "assistant":
                        output_text = msg.get("content", "")
                        break
                return self._build_tokenized_output(prompt_text, output_text)
        elif "instruction" in example:
            # 指令格式
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            output_text = example.get("output", "")
            prompt_text = self.template.format_instruction(instruction, input_text)
            return self._build_tokenized_output(prompt_text, output_text)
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
            return self._build_tokenized_output(prompt_text, output_text)
        else:
            # 简单的input-output格式
            prompt_text = example.get("input", "")
            output_text = example.get("output", "")
            return self._build_tokenized_output(prompt_text, output_text)

    def _build_tokenized_output(self, prompt_text: str, output_text: str) -> Dict[str, Any]:
        """构建分词后的输出"""
        prompt_tokens = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        output_tokens = self.tokenizer.encode(output_text, add_special_tokens=False)

        input_ids = prompt_tokens + output_tokens + [self.tokenizer.eos_token_id]
        labels = [IGNORE_INDEX] * len(prompt_tokens) + output_tokens + [self.tokenizer.eos_token_id]

        return {"input_ids": input_ids, "labels": labels}

    def _tokenize_multi_turn(self, messages: List[Dict[str, str]], max_length: int) -> Dict[str, Any]:
        """多轮对话分词：保留最近N轮，所有assistant回复都参与训练"""
        # 分离system prompt和其他消息
        system_msg = None
        chat_messages = []
        for msg in messages:
            if msg.get("role") == "system":
                system_msg = msg
            else:
                chat_messages.append(msg)

        # 从后往前构建，保留最近的有效轮次
        # 按 (user, assistant) 对分组
        turns = []
        current_turn = {}
        for msg in reversed(chat_messages):
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "assistant":
                current_turn = {"assistant": content, "user": None}
            elif role == "user":
                if "assistant" in current_turn:
                    current_turn["user"] = content
                    turns.insert(0, current_turn)
                    current_turn = {}
                else:
                    # 孤立的user消息（开头），需要保留但可能不完整
                    current_turn["user"] = content
                    turns.insert(0, current_turn)
                    current_turn = {}

        # 从前往后累加长度，找到能放下的轮次
        # system prompt
        system_text = ""
        if system_msg:
            if isinstance(self.template, Qwen3Template):
                content = system_msg.get("content", "")
                system_text = f"<|im_start|>system\n{content}<|im_end|>\n"
            else:
                system_text = f"{system_msg.get('content', '')}\n"

        # 尝试包含所有轮次
        selected_turns = []
        current_length = len(self.tokenizer.encode(system_text, add_special_tokens=False))
        current_length += 1  # eos_token

        for turn in reversed(turns):
            user_content = turn.get("user", "")
            assistant_content = turn.get("assistant", "")

            # 格式化这一轮
            if isinstance(self.template, Qwen3Template):
                turn_text = (
                    f"<|im_start|>user\n{user_content}<|im_end|>\n"
                    f"<|im_start|>assistant\n{assistant_content}<|im_end|>\n"
                )
            else:  # DeepseekTemplate
                turn_text = f"<|User|>{user_content}<|Assistant|>{assistant_content}</s>"

            turn_tokens = self.tokenizer.encode(turn_text, add_special_tokens=False)
            turn_length = len(turn_tokens)

            if current_length + turn_length <= max_length:
                selected_turns.insert(0, turn)
                current_length += turn_length
            else:
                break

        # 构建最终的input_ids和labels
        input_ids = []
        labels = []

        # System prompt（不参与loss）
        if system_msg:
            sys_tokens = self.tokenizer.encode(system_text, add_special_tokens=False)
            input_ids.extend(sys_tokens)
            labels.extend([IGNORE_INDEX] * len(sys_tokens))

        # 处理选中的轮次
        for turn in selected_turns:
            user_content = turn.get("user", "")
            assistant_content = turn.get("assistant", "")

            if isinstance(self.template, Qwen3Template):
                # User部分（不参与loss）
                user_text = (
                    f"<|im_start|>user\n{user_content}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                user_tokens = self.tokenizer.encode(user_text, add_special_tokens=False)
                input_ids.extend(user_tokens)
                labels.extend([IGNORE_INDEX] * len(user_tokens))

                # Assistant部分（参与loss）
                if assistant_content:
                    assistant_text = f"{assistant_content}<|im_end|>\n"
                    assistant_tokens = self.tokenizer.encode(assistant_text, add_special_tokens=False)
                    input_ids.extend(assistant_tokens)
                    labels.extend(assistant_tokens)
            else:  # DeepseekTemplate
                # User部分（不参与loss）
                user_text = f"<|User|>{user_content}<|Assistant|>"
                user_tokens = self.tokenizer.encode(user_text, add_special_tokens=False)
                input_ids.extend(user_tokens)
                labels.extend([IGNORE_INDEX] * len(user_tokens))

                # Assistant部分（参与loss）
                if assistant_content:
                    assistant_tokens = self.tokenizer.encode(assistant_content, add_special_tokens=False)
                    assistant_end = self.tokenizer.encode("</s>", add_special_tokens=False)
                    input_ids.extend(assistant_tokens)
                    input_ids.extend(assistant_end)
                    labels.extend(assistant_tokens)
                    labels.extend(assistant_end)

        # 添加EOS
        input_ids.append(self.tokenizer.eos_token_id)
        labels.append(self.tokenizer.eos_token_id)

        return {"input_ids": input_ids, "labels": labels}

    def _filter_invalid_sequences(self, dataset: Dataset) -> Dataset:
        """过滤无效序列（空output、全为IGNORE_INDEX的labels等会导致NaN的数据）"""
        original_len = len(dataset)

        def is_valid(example):
            if len(example["input_ids"]) == 0:
                return False
            labels = example["labels"]
            if all(label == IGNORE_INDEX for label in labels):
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
        if original_len != len(dataset):
            logging.info(f"过滤了{original_len - len(dataset)}条超过{max_length}的序列")
        return dataset

    def load_dataset(self, data_path: str) -> Dataset:
        """加载并处理数据集"""
        cache_dir = self._get_cache_dir(data_path)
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
