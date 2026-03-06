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

    # 内部使用：配置文件所在目录
    _config_dir: str = field(default="", repr=False)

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

        # 解析日志和输出路径
        if self.logging.output_dir:
            self.logging.output_dir = _resolve(self.logging.output_dir)
        if self.logging.tensorboard_dir:
            self.logging.tensorboard_dir = _resolve(self.logging.tensorboard_dir)

        logging.info(f"路径解析完成，配置目录: {self._config_dir}")
        logging.info(f"  训练数据: {self.data.train_path}")
        logging.info(f"  缓存目录: {self.data.cache_dir}")
        logging.info(f"  输出目录: {self.logging.output_dir}")

    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return asdict(self)

    def apply_platform_overrides(self):
        """应用平台特定的环境变量覆盖（在resolve_paths之后调用）"""
        if self.platform == "ai_platform":
            # AI平台环境变量（这些应该是绝对路径，直接覆盖）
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
