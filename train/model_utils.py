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
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        return tokenizer

    def load_model(self, model_path: str, training_config: TrainingConfig):
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

        # 启用Flash Attention 2
        config._attn_implementation = "flash_attention_2"
        config.gradient_checkpointing = self.config.gradient_checkpointing

        # MoE并行配置
        if self.config.use_moe_parallel:
            config.use_moe_parallel = True

        dtype = torch.bfloat16 if training_config.bf16 else (torch.float16 if training_config.fp16 else torch.float32)

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

        return model


class Qwen3Handler(ModelHandler):
    """Qwen3模型处理器，支持Flash Attention 2"""

    def load_tokenizer(self, model_path: str):
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        return tokenizer

    def load_model(self, model_path: str, training_config: TrainingConfig):
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

        # 启用Flash Attention 2
        config._attn_implementation = "flash_attention_2"
        config.gradient_checkpointing = self.config.gradient_checkpointing

        dtype = torch.bfloat16 if training_config.bf16 else (torch.float16 if training_config.fp16 else torch.float32)

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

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
        elif "qwen3" in model_name or ("qwen" in model_name and "qwen2" not in model_name):
            # Qwen3使用qwen3 handler
            if "qwen3" in model_name or config.get("num_hidden_layers", 0) >= 40:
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


def generate_deepspeed_config(ds_config: DeepSpeedConfig, training_config: TrainingConfig) -> Dict[str, Any]:
    """生成DeepSpeed配置字典"""

    config = {
        "bf16": {"enabled": "auto" if training_config.bf16 else False},
        "fp16": {"enabled": "auto" if training_config.fp16 else False},
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": "auto",
                "betas": "auto",
                "eps": "auto",
                "weight_decay": "auto",
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR" if ds_config.zero_stage == 3 else "WarmupLR",
            "params": {
                "total_num_steps": "auto",
                "warmup_min_lr": "auto",
                "warmup_max_lr": "auto",
                "warmup_num_steps": "auto",
            },
        },
        "zero_optimization": {
            "stage": ds_config.zero_stage,
            "overlap_comm": ds_config.overlap_comm,
            "contiguous_gradients": ds_config.contiguous_gradients,
            "reduce_bucket_size": "auto",
            "sub_group_size": ds_config.sub_group_size,
        },
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "steps_per_print": ds_config.steps_per_print,
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "wall_clock_breakdown": False,
    }

    # Zero-3特定设置
    if ds_config.zero_stage == 3:
        config["zero_optimization"].update(
            {
                "stage3_prefetch_bucket_size": ds_config.prefetch_bucket_size,
                "stage3_param_persistence_threshold": ds_config.param_persistence_threshold,
                "stage3_max_live_parameters": ds_config.max_live_parameters,
                "stage3_max_reuse_distance": ds_config.max_reuse_distance,
                "stage3_gather_16bit_weights_on_model_save": ds_config.gather_16bit_weights_on_model_save,
            }
        )

    return config
