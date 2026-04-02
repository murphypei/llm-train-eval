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
import sys
import time
from datetime import datetime

import torch
from config import TrainConfig
from data_utils import DataProcessor
from model_utils import AutoModelHandler, generate_deepspeed_config
from peft import PeftModel
from transformers import AutoModelForCausalLM, Trainer
from transformers import TrainingArguments as HFTrainingArguments
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState

# ============================================================================
# 训练回调
# ============================================================================


class SpeedMonitorCallback(TrainerCallback):
    """监控训练步耗时"""

    def on_step_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self._step_start = time.time()
        return control

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if hasattr(self, "_step_start") and state.global_step % args.logging_steps == 0:
            step_time = time.time() - self._step_start
            logging.info(f"步耗时: {step_time:.3f}s")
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
        """设置日志配置"""
        log_level = getattr(logging, self.config.logging.log_level.upper(), logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )

        root = logging.getLogger()
        root.setLevel(log_level)
        root.handlers = []

        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        root.addHandler(console)

        logs_dir = self.config.get_logs_dir()
        os.makedirs(logs_dir, exist_ok=True)
        log_file = os.path.join(logs_dir, f"train_{datetime.now():%m%d%H%M}.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

        for name in ("transformers", "torch", "deepspeed", "accelerate", "datasets"):
            logging.getLogger(name).setLevel(log_level)

        logging.info(f"日志设置完成。日志文件: {log_file}")

    def _apply_env_overrides(self):
        """应用环境变量覆盖"""
        self.config.apply_env_overrides()
        logging.info(f"运行平台: {self.config.platform}")

    def _setup_wandb(self):
        """设置Weights & Biases（如启用）"""
        wandb_dir = self.config.get_wandb_dir()
        os.makedirs(wandb_dir, exist_ok=True)
        os.environ["WANDB_DIR"] = wandb_dir

        wb = self.config.logging.wandb
        use_wandb = self.config.logging.report_to in ("wandb", "all")
        os.environ["WANDB_DISABLED"] = "false" if use_wandb else "true"

        if use_wandb:
            for key in ("project", "entity", "run_name", "base_url", "api_key"):
                value = getattr(wb, key)
                if value:
                    env_key = f"WANDB_{key.upper()}"
                    os.environ[env_key] = value

    def _load_model_and_tokenizer(self):
        """加载模型和分词器"""
        logging.info(f"从{self.config.model.name_or_path}加载模型")

        # 获取合适的处理器，传递 LoRA 配置
        handler = AutoModelHandler.get_handler(self.config.model.name_or_path, self.config.model, self.config.lora)

        # 加载分词器
        self.tokenizer = handler.load_tokenizer(self.config.model.name_or_path)

        # 设置分词器最大长度
        self.tokenizer.model_max_length = self.config.model.max_length

        # 确保有pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型（handler 内部已处理梯度检查点）
        use_deepspeed = self.config.deepspeed.enabled
        self.model = handler.load_model(self.config.model.name_or_path, self.config.training, use_deepspeed)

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

        report_to_map = {
            "tensorboard": ["tensorboard"],
            "wandb": ["wandb"],
            "all": ["tensorboard", "wandb"],
            "none": [],
        }
        report_to = report_to_map.get(self.config.logging.report_to, [])

        logging_dir = self.config.get_tensorboard_dir()
        os.makedirs(logging_dir, exist_ok=True)

        deepspeed_config = None
        if self.config.deepspeed.enabled:
            ds_dict = generate_deepspeed_config(self.config.deepspeed, self.config.training)
            ds_path = os.path.join(output_dir, "deepspeed_config.json")
            with open(ds_path, "w") as f:
                json.dump(ds_dict, f, indent=2)
            deepspeed_config = ds_path

        training = self.config.training
        max_steps = training.max_steps if training.max_steps > 0 else -1

        # warmup_ratio 在 epoch 模式下由 Trainer 自动按总步数计算
        warmup_kwargs = {}
        if max_steps > 0:
            warmup_kwargs["warmup_steps"] = int(max_steps * training.warmup_ratio)
        else:
            warmup_kwargs["warmup_ratio"] = training.warmup_ratio

        return HFTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=training.num_epochs,
            per_device_train_batch_size=training.per_device_batch_size,
            per_device_eval_batch_size=training.per_device_batch_size,
            gradient_accumulation_steps=training.gradient_accumulation_steps,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
            lr_scheduler_type=training.lr_scheduler,
            max_steps=max_steps,
            logging_steps=training.logging_steps,
            save_steps=training.save_steps,
            save_total_limit=training.save_total_limit,
            eval_strategy="steps" if self.config.data.eval_path else "no",
            eval_steps=training.eval_steps if self.config.data.eval_path else None,
            fp16=training.fp16,
            bf16=training.bf16,
            tf32=training.tf32,
            seed=training.seed,
            logging_dir=logging_dir,
            report_to=report_to,
            deepspeed=deepspeed_config,
            dataloader_num_workers=self.config.data.preprocessing_num_workers,
            remove_unused_columns=False,
            gradient_checkpointing=self.config.model.gradient_checkpointing,
            torch_compile=False,
            logging_nan_inf_filter=False,
            **warmup_kwargs,
        )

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
        callbacks = [SpeedMonitorCallback()]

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

        # 自动合并 LoRA 权重（只在主进程执行）
        if self._should_merge_lora():
            self._merge_and_save_lora(training_args.output_dir)

        return metrics

    def _should_merge_lora(self) -> bool:
        """检查是否需要合并 LoRA 权重"""
        # 检查是否启用 LoRA 且配置要求合并
        if not self.config.lora.enabled or not self.config.lora.merge_on_save:
            return False
        return True

    def _merge_and_save_lora(self, output_dir: str):
        """合并 LoRA 权重到基础模型并保存（所有 rank 参与，避免 NCCL 超时）"""
        rank = int(os.environ.get("RANK", 0))

        try:
            logging.info(f"[Rank {rank}] 开始合并 LoRA 权重到基础模型...")

            # 重新加载基础模型（所有 rank 都参与，避免 NCCL 超时）
            logging.info(f"[Rank {rank}] 重新加载基础模型: {self.config.model.name_or_path}")
            base_model = AutoModelForCausalLM.from_pretrained(
                self.config.model.name_or_path,
                torch_dtype=self.model.dtype,
                trust_remote_code=True,
            )

            # 加载 LoRA 权重并合并
            logging.info(f"[Rank {rank}] 加载 LoRA 权重并合并...")
            model = PeftModel.from_pretrained(base_model, output_dir)
            model = model.merge_and_unload()

            # 只在 rank 0 保存合并后的模型
            if rank == 0:
                merged_dir = os.path.join(output_dir, "merged")
                os.makedirs(merged_dir, exist_ok=True)
                logging.info(f"[Rank {rank}] 保存合并后的模型到: {merged_dir}")
                model.save_pretrained(merged_dir)
                self.tokenizer.save_pretrained(merged_dir)
                logging.info("[Rank 0] LoRA 权重合并完成！")

            # 同步所有 rank，确保 rank 0 保存完成
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

        except Exception as e:
            logging.error(f"[Rank {rank}] 合并 LoRA 权重失败: {e}")
            logging.error("请手动合并，或使用 peft 库提供的合并工具")
            raise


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

    # 验证配置合法性
    config.validate()

    # 注意：分布式配置由 torchrun 自动设置环境变量
    # HuggingFace Trainer 会自动读取 WORLD_SIZE, RANK, LOCAL_RANK 等变量

    # 创建训练器并运行
    trainer = LLMTrainer(config)
    metrics = trainer.train()

    return metrics


if __name__ == "__main__":
    main()
