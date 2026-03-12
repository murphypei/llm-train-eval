#!/usr/bin/env python3
"""
LLM训练脚本 - 独立实现

一个完全独立的训练脚本，不依赖现有的llm_models包。
支持多种模型架构、DeepSpeed训练，可通过YAML灵活配置。

使用方法：
    单卡训练: python train.py --config config.yaml
    多卡训练: torchrun --nproc_per_node=8 train.py --config config.yaml
"""

import argparse
import json
import logging
import os
import pathlib
import subprocess
import sys
import time
from datetime import datetime

from config import TrainConfig
from data_utils import DataProcessor
from model_utils import AutoModelHandler, generate_deepspeed_config
from transformers import Trainer
from transformers import TrainingArguments as HFTrainingArguments
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState

# ============================================================================
# 训练回调
# ============================================================================


class SpeedMonitorCallback(TrainerCallback):
    """监控和记录训练速度指标"""

    def __init__(self):
        self.step_start_time = None
        self.total_tokens = 0

    def on_step_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self.step_start_time = time.time()
        return control

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if self.step_start_time is not None:
            step_time = time.time() - self.step_start_time
            # 计算每秒token数
            batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps
            # 这是粗略估计；实际token数需要访问批次
            tokens_per_sec = batch_size / step_time if step_time > 0 else 0

            if state.global_step % args.logging_steps == 0:
                logging.info(f"速度: {tokens_per_sec:.2f} 样本/秒, 步耗时: {step_time:.3f}秒")

        return control


class CheckpointRecoveryCallback(TrainerCallback):
    """处理检查点恢复"""

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # 检查现有检查点
        checkpoint_dirs = list(pathlib.Path(args.output_dir).glob("checkpoint-*"))
        if checkpoint_dirs and not state.is_world_process_zero:
            # 只在主进程记录
            return control

        if checkpoint_dirs:
            latest_checkpoint = max(checkpoint_dirs, key=lambda p: int(p.name.split("-")[-1]))
            logging.info(f"发现检查点: {latest_checkpoint}")
            # Trainer会自动从检查点恢复（如果指定）

        return control


# ============================================================================
# 主训练类
# ============================================================================


class LLMTrainer:
    """主训练编排器"""

    def __init__(self, config: TrainConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.trainer = None

        # 设置日志
        self._setup_logging()

    def _setup_logging(self):
        """设置日志配置 - 确保所有日志输出到终端和文件"""
        log_level = getattr(logging, self.config.logging.log_level.upper(), logging.INFO)

        # 创建格式化器
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )

        # 设置根日志器
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)

        # 清除现有处理器，避免重复
        root_logger.handlers = []

        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        # 文件处理器 - 使用 logs 子目录
        logs_dir = self.config.get_logs_dir()
        os.makedirs(logs_dir, exist_ok=True)
        log_file = os.path.join(logs_dir, f"train_{datetime.now():%m%d%H%M}.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

        # 配置第三方库的日志级别，确保它们也能输出
        third_party_loggers = [
            "transformers",
            "torch",
            "deepspeed",
            "accelerate",
            "datasets",
        ]
        for logger_name in third_party_loggers:
            tp_logger = logging.getLogger(logger_name)
            tp_logger.setLevel(log_level)
            # 如果第三方库没有处理器，添加我们的处理器
            if not tp_logger.handlers:
                tp_logger.addHandler(console_handler)
                tp_logger.addHandler(file_handler)

        logging.info(f"日志设置完成。日志文件: {log_file}")

    def _apply_env_overrides(self):
        """应用环境变量覆盖"""
        self.config.apply_env_overrides()

        # 平台特定设置
        if self.config.platform == "ai_platform":
            logging.info("在AI平台上运行")
            # 安装平台特定包（如需要）
            self._install_platform_packages()
        else:
            logging.info("在本地环境运行")

    def _install_platform_packages(self):
        """安装AI平台需要的包"""
        packages = [
            "transformers_stream_generator",
        ]
        for pkg in packages:
            try:
                __import__(pkg)
            except ImportError:
                logging.info(f"正在安装 {pkg}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

    def _setup_wandb(self):
        """设置Weights & Biases（如启用）"""
        # 设置 WandB 目录
        wandb_dir = self.config.get_wandb_dir()
        os.makedirs(wandb_dir, exist_ok=True)
        os.environ["WANDB_DIR"] = wandb_dir

        wb = self.config.logging.wandb

        # 当 report_to 包含 wandb 时启用
        use_wandb = self.config.logging.report_to in ["wandb", "all"]

        if use_wandb:
            os.environ["WANDB_DISABLED"] = "false"
            if wb.project:
                os.environ["WANDB_PROJECT"] = wb.project
            if wb.entity:
                os.environ["WANDB_ENTITY"] = wb.entity
            if wb.run_name:
                os.environ["WANDB_RUN_NAME"] = wb.run_name
            if wb.base_url:
                os.environ["WANDB_BASE_URL"] = wb.base_url
            if wb.api_key:
                os.environ["WANDB_API_KEY"] = wb.api_key
        else:
            os.environ["WANDB_DISABLED"] = "true"

    def _load_model_and_tokenizer(self):
        """加载模型和分词器"""
        logging.info(f"从{self.config.model.name_or_path}加载模型")

        # 获取合适的处理器
        handler = AutoModelHandler.get_handler(self.config.model.name_or_path, self.config.model)

        # 加载分词器
        self.tokenizer = handler.load_tokenizer(self.config.model.name_or_path)

        # 设置分词器最大长度
        self.tokenizer.model_max_length = self.config.model.max_length

        # 确保有pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型
        self.model = handler.load_model(self.config.model.name_or_path, self.config.training)

        # 如请求启用梯度检查点
        if self.config.model.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        logging.info(f"模型已加载: {self.model.__class__.__name__}")
        logging.info(f"模型参数量: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M")

    def _prepare_data(self):
        """准备数据模块"""
        logging.info("准备数据模块")
        processor = DataProcessor(self.config.data, self.config.model, self.tokenizer)
        data_module = processor.build_data_module()
        return data_module

    def _create_training_args(self) -> HFTrainingArguments:
        """创建HuggingFace TrainingArguments"""
        output_dir = self.config.data.output_dir

        # 确定report_to
        report_to = []
        if self.config.logging.report_to == "tensorboard":
            report_to = ["tensorboard"]
        elif self.config.logging.report_to == "wandb":
            report_to = ["wandb"]
        elif self.config.logging.report_to == "all":
            report_to = ["tensorboard", "wandb"]
        elif self.config.logging.report_to == "none":
            report_to = []

        # TensorBoard目录使用固定子目录
        logging_dir = self.config.get_tensorboard_dir()
        os.makedirs(logging_dir, exist_ok=True)

        # 处理DeepSpeed
        deepspeed_config = None
        if self.config.deepspeed.enabled:
            ds_dict = generate_deepspeed_config(self.config.deepspeed, self.config.training)
            # 保存到临时文件
            ds_path = os.path.join(output_dir, "deepspeed_config.json")
            with open(ds_path, "w") as f:
                json.dump(ds_dict, f, indent=2)
            deepspeed_config = ds_path

        # 计算 warmup_steps（避免 warmup_ratio 弃用警告）
        total_steps = self.config.training.max_steps
        if total_steps <= 0:
            # 估算步数：数据集大小 / batch_size / gradient_accumulation * epochs
            # 这里先用 ratio 计算，稍后在训练开始后调整
            warmup_steps = 0
        else:
            warmup_steps = int(total_steps * self.config.training.warmup_ratio)

        args = HFTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.training.num_epochs,
            per_device_train_batch_size=self.config.training.per_device_batch_size,
            per_device_eval_batch_size=self.config.training.per_device_batch_size,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            learning_rate=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
            warmup_steps=warmup_steps,
            lr_scheduler_type=self.config.training.lr_scheduler,
            max_steps=self.config.training.max_steps if self.config.training.max_steps > 0 else -1,
            logging_steps=self.config.training.logging_steps,
            save_steps=self.config.training.save_steps,
            save_total_limit=self.config.training.save_total_limit,
            eval_strategy="steps" if self.config.data.eval_path else "no",
            eval_steps=self.config.training.eval_steps if self.config.data.eval_path else None,
            fp16=self.config.training.fp16,
            bf16=self.config.training.bf16,
            tf32=self.config.training.tf32,
            seed=self.config.training.seed,
            logging_dir=logging_dir,
            report_to=report_to,
            deepspeed=deepspeed_config,
            dataloader_num_workers=self.config.data.preprocessing_num_workers,
            remove_unused_columns=False,
            gradient_checkpointing=self.config.model.gradient_checkpointing,
            torch_compile=False,
            logging_nan_inf_filter=False,
        )

        return args

    def train(self):
        """运行训练"""
        # 应用环境变量覆盖
        self._apply_env_overrides()

        # 设置WandB
        self._setup_wandb()

        # 加载模型和分词器
        self._load_model_and_tokenizer()

        # 准备数据
        data_module = self._prepare_data()

        # 创建训练参数
        training_args = self._create_training_args()

        # 检查现有检查点
        resume_from_checkpoint = None
        checkpoint_dirs = list(pathlib.Path(training_args.output_dir).glob("checkpoint-*"))
        if checkpoint_dirs:
            latest_checkpoint = max(checkpoint_dirs, key=lambda p: int(p.name.split("-")[-1]))
            resume_from_checkpoint = str(latest_checkpoint)
            logging.info(f"从检查点恢复: {resume_from_checkpoint}")

        # 创建回调
        callbacks = [
            SpeedMonitorCallback(),
            CheckpointRecoveryCallback(),
        ]

        # 创建训练器
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            callbacks=callbacks,
            **data_module,
        )

        # 记录配置
        logging.info(f"训练配置: {self.config}")
        logging.info(f"训练参数: {training_args}")

        # 训练
        train_result = self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        # 记录指标
        metrics = train_result.metrics
        self.trainer.log_metrics("train", metrics)
        self.trainer.save_metrics("train", metrics)

        # 保存最终模型
        self.trainer.save_state()
        self.trainer.save_model()

        logging.info("训练完成！")
        logging.info(f"最终模型保存到: {training_args.output_dir}")

        return metrics


# ============================================================================
# 入口点
# ============================================================================


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="LLM训练脚本")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="YAML配置文件路径",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="分布式训练的本地rank（由torchrun自动设置）",
    )
    return parser.parse_args()


def main():
    """主入口"""
    args = parse_args()

    # 加载配置
    config = TrainConfig.from_yaml(args.config)

    # 解析相对路径（相对于配置文件所在目录）
    config.resolve_paths()

    # 注意：分布式配置由 torchrun 自动设置环境变量
    # HuggingFace Trainer 会自动读取 WORLD_SIZE, RANK, LOCAL_RANK 等变量

    # 创建训练器并运行
    trainer = LLMTrainer(config)
    metrics = trainer.train()

    return metrics


if __name__ == "__main__":
    main()
