"""
训练配置模块
"""

import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Union

import yaml


@dataclass
class ModelConfig:
    """模型配置"""

    name_or_path: str = field(default="")
    sft_type: str = field(default="qwen3", metadata={"help": "模板类型: deepseek, qwen3"})
    max_length: int = field(default=4096)

    # 优化选项
    use_flash_attention: bool = field(default=True)
    use_fused_rms_norm: bool = field(default=True)
    gradient_checkpointing: bool = field(default=False)
    use_moe_parallel: bool = field(default=False)
    use_pack_qkv_mlp: bool = field(default=False)


@dataclass
class DataConfig:
    """数据配置"""

    train_path: str = field(default="")
    eval_path: Optional[str] = field(default=None)
    cache_dir: str = field(default="./data_cache")
    preprocessing_num_workers: int = field(default=16)

    # 数据优化
    concat_to_max_length: bool = field(default=False)
    mix_up_epochs: bool = field(default=False)
    share_kv_cache: bool = field(default=False)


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
    """DeepSpeed配置"""

    enabled: bool = field(default=True)
    zero_stage: int = field(default=3)

    # Zero-3特定配置
    prefetch_bucket_size: Union[str, int] = field(default="auto")
    param_persistence_threshold: Union[str, int] = field(default="auto")
    max_live_parameters: float = field(default=1e9)
    max_reuse_distance: float = field(default=1e9)
    gather_16bit_weights_on_model_save: bool = field(default=True)

    # 通用优化
    overlap_comm: bool = field(default=True)
    contiguous_gradients: bool = field(default=True)
    sub_group_size: float = field(default=1e9)
    steps_per_print: int = field(default=2000)


@dataclass
class WandbConfig:
    """Weights & Biases配置"""

    enabled: bool = field(default=False)
    project: str = field(default="sft-training")
    entity: str = field(default="")
    base_url: str = field(default="")
    api_key: str = field(default="")


@dataclass
class LoggingConfig:
    """日志配置"""

    output_dir: str = field(default="./outputs")
    log_level: str = field(default="info")
    report_to: str = field(default="tensorboard")  # tensorboard, wandb, none
    tensorboard_dir: Optional[str] = field(default=None)
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class DistributedConfig:
    """分布式训练配置（通常从环境变量读取）"""

    nnodes: int = field(default=1)
    nproc_per_node: int = field(default=8)
    node_rank: int = field(default=0)
    master_addr: str = field(default="localhost")
    master_port: int = field(default=12375)


@dataclass
class TrainConfig:
    """主训练配置"""

    platform: str = field(default="local")  # local, ai_platform
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    deepspeed: DeepSpeedConfig = field(default_factory=DeepSpeedConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrainConfig":
        """从YAML文件加载配置"""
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

        return _create_dataclass(cls, config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return asdict(self)

    def apply_platform_overrides(self):
        """应用平台特定的环境变量覆盖"""
        if self.platform == "ai_platform":
            # AI平台环境变量
            env_mappings = {
                "model.name_or_path": "BASE_MODEL_PATH",
                "logging.output_dir": "DATA_OUTPUT_DIR",
                "data.cache_dir": "DATA_CACHE_DIR",
                "logging.tensorboard_dir": "TENSORBOARD_LOG_DIR",
            }

            for config_path, env_var in env_mappings.items():
                if env_var in os.environ:
                    value = os.environ[env_var]
                    parts = config_path.split(".")
                    obj = self
                    for part in parts[:-1]:
                        obj = getattr(obj, part)
                    setattr(obj, parts[-1], value)
                    logging.info(f"应用AI平台覆盖: {config_path} = {value}")

            # 从MODEL_NAME获取任务名称
            if "MODEL_NAME" in os.environ:
                os.environ["WANDB_PROJECT"] = os.environ["MODEL_NAME"]
