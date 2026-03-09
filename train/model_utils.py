"""
模型加载模块 - 支持Deepseek和Qwen3
"""

import json
import logging
import os
from typing import Any, Dict

import torch
from config import DeepSpeedConfig, ModelConfig, TrainingConfig
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


class ModelHandler:
    """模型处理器基类"""

    def __init__(self, config: ModelConfig):
        self.config = config

    def load_tokenizer(self, model_path: str):
        raise NotImplementedError

    def load_model(self, model_path: str, training_config: TrainingConfig):
        raise NotImplementedError


class DeepseekHandler(ModelHandler):
    """DeepSeek模型处理器，支持MoE"""

    def load_tokenizer(self, model_path: str):
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=True,
            )
        except Exception as e:
            logging.warning(f"FastTokenizer loading failed: {e}, falling back to slow tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=False,
            )
        return tokenizer

    def load_model(self, model_path: str, training_config: TrainingConfig):
        dtype = torch.bfloat16 if training_config.bf16 else (torch.float16 if training_config.fp16 else torch.float32)

        # Build loading kwargs for transformers 5.x
        load_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
        }

        # Enable Flash Attention 2 if requested (transformers 5.x API)
        if self.config.use_flash_attention:
            load_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **load_kwargs
        )

        # Apply gradient checkpointing after loading if requested
        if self.config.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        return model


class Qwen3Handler(ModelHandler):
    """Qwen3模型处理器，支持Flash Attention 2"""

    def load_tokenizer(self, model_path: str):
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=True,
            )
        except Exception as e:
            logging.warning(f"FastTokenizer loading failed: {e}, falling back to slow tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=False,
            )
        return tokenizer

    def load_model(self, model_path: str, training_config: TrainingConfig):
        dtype = torch.bfloat16 if training_config.bf16 else (torch.float16 if training_config.fp16 else torch.float32)

        # Build loading kwargs for transformers 5.x
        load_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
        }

        # Enable Flash Attention 2 if requested (transformers 5.x API)
        if self.config.use_flash_attention:
            load_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **load_kwargs
        )

        # Apply gradient checkpointing after loading if requested
        if self.config.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        return model


class AutoModelHandler:
    """基于模型类型自动选择处理器 - 仅支持deepseek和qwen3"""

    HANDLERS = {
        "deepseek": DeepseekHandler,
        "qwen3": Qwen3Handler,
    }

    @classmethod
    def detect_model_type(cls, model_path: str) -> str:
        """从config.json检测模型类型"""
        config_path = os.path.join(model_path, "config.json")
        if not os.path.exists(config_path):
            raise ValueError(f"在{model_path}中找不到config.json")

        with open(config_path, "r") as f:
            config = json.load(f)

        model_type = config.get("model_type", "").lower()
        model_name = config.get("_name_or_path", "").lower()
        logging.info(f"detect model type {model_type}, model name: {model_name}")

        # 基于模型名的特殊处理
        if "deepseek" in model_name or "deepseek" in model_type:
            logging.info("use deepseek model handler")
            return "deepseek"
        elif "qwen3" in model_name or "qwen3" in model_type:
            logging.info("use qwen3 model handler")
            return "qwen3"

        # 默认使用qwen3
        logging.warning(f"未知模型类型'{model_type}'，使用Qwen3处理器")
        return "qwen3"

    @classmethod
    def get_handler(cls, model_path: str, config: ModelConfig) -> ModelHandler:
        """获取模型的合适处理器"""
        model_type = cls.detect_model_type(model_path)
        handler_class = cls.HANDLERS.get(model_type)

        if handler_class is None:
            logging.warning(f"未找到'{model_type}'的处理器，使用Qwen3处理器")
            handler_class = Qwen3Handler

        logging.info(f"get model handler: {handler_class.__name__}")
        return handler_class(config)


def load_deepspeed_config(config_path: str) -> Dict[str, Any]:
    """从JSON文件加载DeepSpeed配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    logging.info(f"从文件加载DeepSpeed配置: {config_path}")
    return config


def generate_deepspeed_config(ds_config: DeepSpeedConfig, training_config: TrainingConfig) -> Dict[str, Any]:
    """根据 stage 从 ds_configs/ 目录加载对应的 DeepSpeed 配置"""
    # 获取 ds_configs 目录路径（与 model_utils.py 同级）
    ds_configs_dir = os.path.join(os.path.dirname(__file__), "ds_configs")
    config_file = f"ds_zero{ds_config.stage}.json"
    config_path = os.path.join(ds_configs_dir, config_file)

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"DeepSpeed配置文件不存在: {config_path}")

    return load_deepspeed_config(config_path)
