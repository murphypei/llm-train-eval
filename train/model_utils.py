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


def get_torch_dtype(training_config: TrainingConfig | str) -> torch.dtype:
    """根据训练配置或字符串获取 torch dtype

    Args:
        training_config: TrainingConfig对象或dtype字符串 ("bf16", "fp16", "float32"等)

    Returns:
        torch.dtype
    """
    dtype_map = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }

    if isinstance(training_config, str):
        dtype_str = training_config.lower()
        if dtype_str not in dtype_map:
            raise ValueError(f"不支持的dtype字符串: {training_config}，支持: {list(dtype_map.keys())}")
        return dtype_map[dtype_str]

    # TrainingConfig对象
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


def load_tokenizer(model_path: str, use_fast: bool = True):
    """加载分词器

    Args:
        model_path: 模型路径
        use_fast: 是否使用fast tokenizer

    Returns:
        PreTrainedTokenizer
    """
    try:
        return AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=use_fast,
        )
    except Exception as e:
        if use_fast:
            logging.warning(f"FastTokenizer loading failed: {e}, falling back to slow tokenizer")
            return load_tokenizer(model_path, use_fast=False)
        raise


def load_model(
    model_path: str,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    lora_config: LoraConfig | None = None,
    use_deepspeed: bool = False,
):
    """加载模型

    Args:
        model_path: 模型路径
        model_config: 模型配置
        training_config: 训练配置
        lora_config: LoRA配置（可选）
        use_deepspeed: 是否使用DeepSpeed

    Returns:
        加载的模型
    """
    lora_config = lora_config or LoraConfig()
    bnb_config = get_quantization_config(lora_config)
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

    if model_config.use_flash_attention:
        load_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model = apply_lora(model, lora_config)

    if model_config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    return model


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
