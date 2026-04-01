"""
模型加载模块 - 支持Deepseek、Qwen3 和 QLoRA
"""

import json
import logging
import os
from typing import Any, Dict

import torch
from config import DeepSpeedConfig, LoraConfig, ModelConfig, TrainingConfig
from peft import LoraConfig as PEFT_LoraConfig
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def get_torch_dtype(training_config: TrainingConfig) -> torch.dtype:
    """根据训练配置获取 torch dtype"""
    if training_config.bf16:
        return torch.bfloat16
    elif training_config.fp16:
        return torch.float16
    else:
        return torch.float32


def apply_lora(model: torch.nn.Module, lora_config: LoraConfig) -> torch.nn.Module:
    """应用 LoRA/QLoRA 到模型

    Args:
        model: 原始模型或量化后的模型
        lora_config: LoRA 配置

    Returns:
        应用了 LoRA 的模型
    """
    if not lora_config.enabled:
        return model

    logging.info(
        f"应用 LoRA 配置: r={lora_config.r}, alpha={lora_config.alpha}, "
        f"dropout={lora_config.dropout}, use_qlora={lora_config.use_qlora}"
    )

    # 如果是 QLoRA (4-bit/8-bit 量化模型)，需要先准备
    if lora_config.use_qlora:
        logging.info("准备量化模型用于训练...")
        # 检查模型是否已启用梯度检查点
        has_gc = hasattr(model, "gradient_checkpointing_enabled")
        gc_enabled = model.gradient_checkpointing_enabled if has_gc else False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gc_enabled)

    # 创建 PEFT LoRA 配置
    peft_lora_config = PEFT_LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.alpha,
        target_modules=lora_config.target_modules,
        lora_dropout=lora_config.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # 嵌入层和 LM head 可训练性
        modules_to_save=(["embed_tokens"] if lora_config.trainable_embeddings else [])
        + (["lm_head"] if lora_config.trainable_lm_head else []),
    )

    # 应用 LoRA
    model = get_peft_model(model, peft_lora_config)

    # 打印可训练参数信息
    model.print_trainable_parameters()

    return model


def get_quantization_config(lora_config: LoraConfig) -> BitsAndBytesConfig | None:
    """根据 LoRA 配置生成量化配置

    Args:
        lora_config: LoRA 配置

    Returns:
        BitsAndBytesConfig 或 None (如果不使用 QLoRA)
    """
    if not lora_config.enabled or not lora_config.use_qlora:
        return None

    if lora_config.quantization_bits == 4:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=lora_config.double_quant,
            bnb_4bit_quant_type=lora_config.quant_type,  # nf4 or fp4
        )
        logging.info(
            f"使用 4-bit 量化: quant_type={lora_config.quant_type}, " f"double_quant={lora_config.double_quant}"
        )
    elif lora_config.quantization_bits == 8:
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_8bit_compute_dtype=torch.bfloat16,
        )
        logging.info("使用 8-bit 量化")
    else:
        raise ValueError(f"不支持的量化位数: {lora_config.quantization_bits}，仅支持 4 或 8")

    return bnb_config


class ModelHandler:
    """模型处理器基类"""

    def __init__(self, model_config: ModelConfig, lora_config: LoraConfig | None = None):
        self.config = model_config
        self.lora_config = lora_config or LoraConfig()

    def load_tokenizer(self, model_path: str):
        raise NotImplementedError

    def load_model(self, model_path: str, training_config: TrainingConfig, use_deepspeed: bool = False):
        raise NotImplementedError


class GenericHandler(ModelHandler):
    """通用模型处理器 - 支持 DeepSeek、Qwen3 等 AutoModelForCausalLM 模型"""

    def load_tokenizer(self, model_path: str):
        try:
            return AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=True,
            )
        except Exception as e:
            logging.warning(f"FastTokenizer loading failed: {e}, falling back to slow tokenizer")
            return AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=False,
            )

    def load_model(self, model_path: str, training_config: TrainingConfig, use_deepspeed: bool = False):
        bnb_config = get_quantization_config(self.lora_config)
        use_qlora = bnb_config is not None

        # 构建基础 load_kwargs
        if use_qlora:
            load_kwargs = {
                "quantization_config": bnb_config,
                "trust_remote_code": True,
                "device_map": "auto",
            }
            logging.info("使用 QLoRA 量化加载模型 (device_map=auto)")
        else:
            dtype = get_torch_dtype(training_config)
            load_kwargs = {
                "torch_dtype": dtype,
                "trust_remote_code": True,
            }
            # DeepSpeed 训练时不设置 device_map，让 ZeRO 自动分片
            if use_deepspeed:
                logging.info(f"DeepSpeed + LoRA: 模型加载到 CPU，dtype={dtype}，由 ZeRO 自动分片")
            else:
                load_kwargs["device_map"] = "auto"
                logging.info(f"使用 dtype={dtype} 加载模型 (device_map=auto)")

        if self.config.use_flash_attention:
            load_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        model = apply_lora(model, self.lora_config)

        if self.config.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        return model


class AutoModelHandler:
    """基于模型类型自动选择处理器"""

    HANDLERS = {
        "deepseek": GenericHandler,
        "qwen3": GenericHandler,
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
    def get_handler(cls, model_path: str, config: ModelConfig, lora_config: LoraConfig | None = None) -> ModelHandler:
        """获取模型的合适处理器"""
        model_type = cls.detect_model_type(model_path)
        handler_class = cls.HANDLERS.get(model_type)

        if handler_class is None:
            logging.warning(f"未找到'{model_type}'的处理器，使用通用处理器")
            handler_class = GenericHandler

        logging.info(f"get model handler: {handler_class.__name__}")
        return handler_class(config, lora_config)


def load_deepspeed_config(config_path: str) -> Dict[str, Any]:
    """从JSON文件加载DeepSpeed配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    logging.info(f"从文件加载DeepSpeed配置: {config_path}")
    return config


def generate_deepspeed_config(ds_config: DeepSpeedConfig, training_config: TrainingConfig) -> Dict[str, Any]:
    """从 ds_configs/ 目录加载 DeepSpeed 配置"""
    ds_configs_dir = os.path.join(os.path.dirname(__file__), "ds_configs")
    config_file = f"{ds_config.config_name}.json"
    config_path = os.path.join(ds_configs_dir, config_file)

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"DeepSpeed配置文件不存在: {config_path}")

    return load_deepspeed_config(config_path)
