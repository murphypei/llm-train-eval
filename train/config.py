"""
训练配置模块
"""

import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import yaml


@dataclass
class LoraConfig:
    """LoRA/QLoRA 配置"""

    # 是否启用 LoRA
    enabled: bool = field(default=False)

    # LoRA 秩（越大效果越好但显存占用越多）
    r: int = field(default=64, metadata={"help": "LoRA 秩，推荐 64-256"})

    # LoRA alpha（缩放因子）
    alpha: int = field(default=128, metadata={"help": "LoRA alpha，推荐 r 的 2 倍"})

    # Dropout 率
    dropout: float = field(default=0.05)

    # 是否使用 QLoRA (4-bit 量化)
    use_qlora: bool = field(default=False, metadata={"help": "启用 QLoRA 4-bit 量化"})

    # 量化配置 (仅 QLoRA 有效)
    quantization_bits: int = field(default=4, metadata={"help": "量化位数: 4 或 8"})
    double_quant: bool = field(default=True, metadata={"help": "嵌套量化，节省显存"})
    quant_type: str = field(default="nf4", metadata={"help": "量化类型: nf4 或 fp4"})

    # 目标模块（自动检测，通常不需要修改）
    target_modules: list = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    # 是否可训练 Embedding 和 LM Head
    trainable_embeddings: bool = field(default=False)
    trainable_lm_head: bool = field(default=False)


@dataclass
class ModelConfig:
    """模型配置"""

    name_or_path: str = field(default="")
    sft_type: str = field(default="qwen3", metadata={"help": "模板类型: deepseek, qwen3"})
    max_length: int = field(default=4096)

    # 优化选项
    use_flash_attention: bool = field(default=True)
    gradient_checkpointing: bool = field(default=False)


@dataclass
class DataConfig:
    """数据配置"""

    train_path: str = field(default="")
    eval_path: Optional[str] = field(default=None)
    cache_dir: str = field(default="./data_cache")
    output_dir: str = field(default="./outputs")
    preprocessing_num_workers: int = field(default=16)

    # 多轮对话训练配置
    multi_turn_training: bool = field(
        default=False,
        metadata={"help": "是否启用多轮对话训练。启用时所有assistant回复都参与loss计算，否则只训练最后一条"}
    )


@dataclass
class TrainingConfig:
    """训练超参数"""

    seed: int = field(default=276709)
    num_epochs: float = field(default=3)
    per_device_batch_size: int = field(default=2)
    gradient_accumulation_steps: int = field(default=4)

    # 学习率
    learning_rate: float = field(default=2.0e-5)
    weight_decay: float = field(default=0.1)
    warmup_ratio: float = field(default=0.03)
    lr_scheduler: str = field(default="cosine")

    # 训练控制
    max_steps: int = field(default=-1)
    save_steps: int = field(default=500)
    save_total_limit: int = field(default=1)
    logging_steps: int = field(default=10)
    eval_steps: int = field(default=500)

    # 精度
    fp16: bool = field(default=False)
    bf16: bool = field(default=True)
    tf32: bool = field(default=True)


@dataclass
class DeepSpeedConfig:
    """DeepSpeed配置

    从 ds_configs/ 目录加载配置文件:
    - config_name="ds_zero1" -> ds_configs/ds_zero1.json
    - config_name="ds_zero2" -> ds_configs/ds_zero2.json
    - config_name="ds_zero3" -> ds_configs/ds_zero3.json
    - config_name="ds_zero3_offload" -> ds_configs/ds_zero3_offload.json
    """

    enabled: bool = field(default=True)
    config_name: str = field(default="ds_zero3", metadata={"help": "DeepSpeed配置文件名，如 ds_zero3, ds_zero3_offload"})


@dataclass
class WandbConfig:
    """Weights & Biases配置"""

    project: str = field(default="sft-training")
    entity: str = field(default="")
    run_name: Optional[str] = field(default=None)
    base_url: str = field(default="")
    api_key: str = field(default="")


@dataclass
class LoggingConfig:
    """日志配置"""

    log_level: str = field(default="info")
    report_to: str = field(default="tensorboard")  # tensorboard, wandb, none
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class TrainConfig:
    """主训练配置"""

    platform: str = field(default="local")  # local, ai_platform
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    deepspeed: DeepSpeedConfig = field(default_factory=DeepSpeedConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)  # LoRA/QLoRA 配置

    # 内部使用：配置文件所在目录
    _config_dir: str = field(default="", repr=False)

    def validate(self) -> None:
        """验证配置是否合法，冲突时抛出 ValueError"""
        ds_enabled = self.deepspeed.enabled
        lora_enabled = self.lora.enabled
        use_qlora = self.lora.use_qlora

        # 只有 QLoRA + DeepSpeed 是冲突的
        if ds_enabled and lora_enabled and use_qlora:
            msg = (
                "配置冲突: DeepSpeed + QLoRA 同时启用\n"
                "\n原因: bitsandbytes 4-bit 量化与 DeepSpeed ZeRO 不兼容。\n"
                "\n推荐方案（二选一）:\n"
                "1. 显存紧张: 只用 QLoRA (use_qlora=true), 关闭 DeepSpeed (enabled=false)\n"
                "2. 追求效果: 使用 DeepSpeed ZeRO-3 + 普通 LoRA (use_qlora=false)\n"
            )
            raise ValueError(msg)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrainConfig":
        """从YAML文件加载配置"""
        # 获取配置文件所在目录的绝对路径
        config_dir = os.path.abspath(os.path.dirname(yaml_path))

        with open(yaml_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

        def _create_dataclass(cls, data):
            """递归地从字典创建数据类"""
            if data is None:
                return cls()
            field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}
            kwargs = {}
            for key, value in data.items():
                if key in cls.__dataclass_fields__:
                    field_type = field_types[key]
                    # 处理嵌套数据类
                    if hasattr(field_type, "__dataclass_fields__"):
                        kwargs[key] = _create_dataclass(field_type, value)
                    else:
                        kwargs[key] = value
            return cls(**kwargs)

        config = _create_dataclass(cls, config_dict)
        config._config_dir = config_dir
        return config

    def resolve_paths(self):
        """将相对路径解析为相对于配置文件的绝对路径

        支持两种路径配置方式:
        - 相对路径: 相对于配置文件所在的目录
        - 绝对路径: 使用配置的绝对路径（包括以 ~ 开头的用户目录路径）
        """
        if not self._config_dir:
            return

        def _resolve(path: str) -> str:
            """解析路径：相对路径基于配置文件目录，绝对路径保持不变"""
            if not path:
                return path

            # 展开用户目录 ~ 为绝对路径
            if path.startswith("~"):
                return os.path.expanduser(path)

            # 已经是绝对路径，直接使用
            if os.path.isabs(path):
                return path

            # 相对路径：基于配置文件所在目录
            return os.path.join(self._config_dir, path)

        # 解析数据路径
        if self.data.train_path:
            self.data.train_path = _resolve(self.data.train_path)
        if self.data.eval_path:
            self.data.eval_path = _resolve(self.data.eval_path)
        if self.data.cache_dir:
            self.data.cache_dir = _resolve(self.data.cache_dir)

        # 解析输出目录
        if self.data.output_dir:
            self.data.output_dir = _resolve(self.data.output_dir)

        logging.info(f"路径解析完成，配置目录: {self._config_dir}")
        logging.info(f"  训练数据: {self.data.train_path}")
        logging.info(f"  缓存目录: {self.data.cache_dir}")
        logging.info(f"  输出目录: {self.data.output_dir}")

    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return asdict(self)

    def apply_env_overrides(self):
        """应用环境变量覆盖（在resolve_paths之后调用）

        支持的环境变量:
        - BASE_MODEL_PATH: 覆盖模型路径
        - TRAIN_DATASET_PATH: 覆盖训练数据路径
        - EVAL_DATASET_PATH: 覆盖评估数据路径
        - DATA_CACHE_DIR: 覆盖缓存目录
        - DATA_OUTPUT_DIR: 覆盖输出目录
        - WANDB_PROJECT_NAME: 覆盖WandB项目名称
        - WANDB_RUN_NAME: 覆盖WandB运行名称
        - WANDB_ENTITY: 覆盖WandB实体/团队
        - WANDB_BASE_URL: 覆盖WandB服务器地址
        - WANDB_API_KEY: 覆盖WandB API密钥
        """
        core_mappings = {
            "BASE_MODEL_PATH": (self.model, "name_or_path"),
            "TRAIN_DATASET_PATH": (self.data, "train_path"),
            "EVAL_DATASET_PATH": (self.data, "eval_path"),
            "DATA_CACHE_DIR": (self.data, "cache_dir"),
            "DATA_OUTPUT_DIR": (self.data, "output_dir"),
        }
        for env_var, (obj, attr) in core_mappings.items():
            if env_var in os.environ:
                value = os.environ[env_var]
                setattr(obj, attr, value)
                logging.info(f"应用环境变量覆盖: {attr} = {value}")

        # WandB 配置
        wandb_mappings = {
            "WANDB_PROJECT_NAME": "project",
            "WANDB_RUN_NAME": "run_name",
            "WANDB_ENTITY": "entity",
            "WANDB_BASE_URL": "base_url",
            "WANDB_API_KEY": "api_key",
        }
        for env_var, attr in wandb_mappings.items():
            if env_var in os.environ:
                value = os.environ[env_var]
                setattr(self.logging.wandb, attr, value)
                logging.info(f"应用WandB环境变量: {attr} = {value}")

    def get_logs_dir(self) -> str:
        """获取日志目录路径"""
        return os.path.join(self.data.output_dir, "logs")

    def get_tensorboard_dir(self) -> str:
        """获取 TensorBoard 目录路径"""
        return os.path.join(self.data.output_dir, "tensorboard")

    def get_wandb_dir(self) -> str:
        """获取 WandB 目录路径"""
        return os.path.join(self.data.output_dir, "wandb")
