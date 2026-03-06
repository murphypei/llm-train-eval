# LLM训练实现文档

## 目录

1. [快速开始](#1-快速开始)
2. [架构概览](#2-架构概览)
3. [配置参数详解](#3-配置参数详解)
4. [实现逻辑说明](#4-实现逻辑说明)
5. [特殊处理说明](#5-特殊处理说明)
6. [平台适配说明](#6-平台适配说明)
7. [扩展指南](#7-扩展指南)
8. [故障排查](#8-故障排查)

---

## 1. 快速开始

### 环境依赖

```bash
pip install torch>=2.0.0 transformers>=4.37.0 deepspeed>=0.12.0
pip install accelerate>=0.26.0 datasets pyyaml tqdm numpy sentencepiece
```

特定模型需要的可选依赖：
```bash
pip install flash-attn>=2.0.0  # 用于Flash Attention加速
pip install apex  # 用于Fused RMS Norm优化
pip install wandb tensorboard  # 用于实验追踪和日志可视化
```

### 基本用法

```bash
# 单卡训练
python train.py --config config.yaml

# 单机多卡训练
 torchrun --nproc_per_node=8 train.py --config config.yaml

# 多机训练（2个节点，每个节点8张卡）
# 节点0：
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=<ip> train.py --config config.yaml
# 节点1：
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=<ip> train.py --config config.yaml
```

---

## 2. 架构概览

### 2.1 文件结构

```
train/
├── config.py             # 配置管理 (TrainConfig, 数据类)
├── data_utils.py         # 对话模板 + 数据处理
│   ├── PromptTemplate (TEMPLATES 注册表)
│   ├── DataProcessor
│   └── DataCollatorForSupervisedDataset
├── model_utils.py        # 模型加载 + DeepSpeed配置
│   ├── ModelHandler
│   ├── AutoModelHandler (自动检测)
│   └── generate_deepspeed_config()
├── train.py              # 训练编排
│   ├── LLMTrainer
│   ├── SpeedMonitorCallback
│   └── CheckpointRecoveryCallback
├── config.yaml           # 本地环境配置
├── config_ai_platform.yaml # AI平台专用配置
└── IMPLEMENTATION.md     # 本文档
```

### 2.2 组件关系

```
config.py: TrainConfig (从YAML加载)
    │
    ├──► model_utils.py: ModelHandler (根据model_type自动选择)
    │       ├── DeepseekHandler
    │       └── Qwen3Handler
    │
    ├──► data_utils.py: DataProcessor (使用PromptTemplate)
    │       ├── DeepseekTemplate
    │       └── Qwen3Template
    │
    ├──► model_utils.py: generate_deepspeed_config()
    │
    └──► train.py: LLMTrainer (编排所有组件)
            └── HuggingFace Trainer
                ├── SpeedMonitorCallback (速度监控)
                └── CheckpointRecoveryCallback (检查点恢复)
```

### 2.3 设计理念

1. **模块化设计**：按职责拆分为 config/data_utils/model_utils/train 四个模块
2. **配置驱动**：所有参数通过YAML管理，无需修改代码
3. **自动检测**：自动检测模型类型，自动应用优化
4. **平台无关**：同一套代码在本地机器和AI平台都能运行
5. **无外部依赖**：不依赖现有的 `llm_models` 包
6. **精简专注**：仅支持 Qwen3 和 Deepseek 两种模型

### 2.4 支持的模型

当前仅支持以下两种模型架构：

| 模型 | Handler | 模板 |
|------|---------|------|
| Qwen3 | `Qwen3Handler` | `Qwen3Template` |
| DeepSeek | `DeepseekHandler` | `DeepseekTemplate` |

---

## 3. 配置参数详解

### 3.1 平台配置

| 参数 | 类型 | 默认值 | 说明 |
|-----------|------|---------|-------------|
| `platform` | 字符串 | "local" | 执行环境：`"local"` 或 `"ai_platform"` |

**重要**：当设置 `platform: "ai_platform"` 时，以下环境变量会覆盖配置文件中的值：

| 环境变量 | 覆盖的配置项 | 说明 |
|---------------------|----------------------|-------------|
| `BASE_MODEL_PATH` | `model.name_or_path` | 平台存储上的模型路径 |
| `DATA_OUTPUT_DIR` | `logging.output_dir` | 检查点输出目录 |
| `DATA_CACHE_DIR` | `data.cache_dir` | 数据预处理缓存目录 |
| `TENSORBOARD_LOG_DIR` | `logging.tensorboard_dir` | TensorBoard日志目录 |
| `MODEL_NAME` | `wandb.project` | WandB项目名称 |

### 3.2 模型配置

| 参数 | 类型 | 默认值 | 说明 |
|-----------|------|---------|-------------|
| `model.name_or_path` | 字符串 | "" | 模型路径或HuggingFace模型名 |
| `model.sft_type` | 字符串 | "qwen3" | 数据格式化模板类型：`"deepseek"` 或 `"qwen3"` |
| `model.max_length` | 整数 | 4096 | 最大序列长度 |
| `model.optimization.use_flash_attention` | 布尔 | true | 启用Flash Attention加速 |
| `model.optimization.use_fused_rms_norm` | 布尔 | true | 启用Fused RMS Norm优化（需要apex） |
| `model.optimization.gradient_checkpointing` | 布尔 | false | 用计算换显存 |
| `model.optimization.use_moe_parallel` | 布尔 | false | MoE模型的专家并行 |
| `model.optimization.use_pack_qkv_mlp` | 布尔 | false | 打包QKV/MLP权重 |

### 3.3 数据配置

| 参数 | 类型 | 默认值 | 说明 |
|-----------|------|---------|-------------|
| `data.train_path` | 字符串 | "" | 训练数据文件（JSON/JSONL格式） |
| `data.eval_path` | 字符串 | null | 评估数据文件（可选） |
| `data.cache_dir` | 字符串 | "./data_cache" | 预处理数据的缓存目录 |
| `data.preprocessing_num_workers` | 整数 | 16 | 预处理工作进程数 |
| `data.concat_to_max_length` | 布尔 | false | 将短样本拼接成长样本 |
| `data.mix_up_epochs` | 布尔 | false | 跨epoch混合数据 |
| `data.share_kv_cache` | 布尔 | false | 共享prompt的KV Cache |

### 3.4 训练配置

| 参数 | 类型 | 默认值 | 说明 |
|-----------|------|---------|-------------|
| `training.seed` | 整数 | 276709 | 随机种子 |
| `training.num_epochs` | 浮点数 | 3 | 训练轮数（可以是小数） |
| `training.per_device_batch_size` | 整数 | 2 | 每张卡的批次大小 |
| `training.gradient_accumulation_steps` | 整数 | 4 | 梯度累积步数 |
| `training.learning_rate` | 浮点数 | 2e-5 | 学习率 |
| `training.weight_decay` | 浮点数 | 0.1 | 权重衰减 |
| `training.warmup_ratio` | 浮点数 | 0.03 | 预热比例 |
| `training.lr_scheduler` | 字符串 | "cosine" | 学习率调度器类型 |
| `training.max_steps` | 整数 | -1 | 最大训练步数（-1表示使用epochs） |
| `training.save_steps` | 整数 | 500 | 保存检查点的频率 |
| `training.save_total_limit` | 整数 | 1 | 保留的最大检查点数量 |
| `training.fp16` | 布尔 | false | FP16混合精度 |
| `training.bf16` | 布尔 | true | BF16混合精度 |
| `training.tf32` | 布尔 | true | TF32模式（仅Ampere架构GPU） |

### 3.5 DeepSpeed配置

| 参数 | 类型 | 默认值 | 说明 |
|-----------|------|---------|-------------|
| `deepspeed.enabled` | 布尔 | true | 启用DeepSpeed |
| `deepspeed.zero_stage` | 整数 | 3 | ZeRO阶段（1/2/3） |
| `deepspeed.zero3.prefetch_bucket_size` | 字符串/整数 | "auto" | 预取桶大小 |
| `deepspeed.zero3.param_persistence_threshold` | 字符串/整数 | "auto" | 小参数阈值 |
| `deepspeed.zero3.max_live_parameters` | 浮点数 | 1e9 | GPU中驻留的最大参数数 |
| `deepspeed.zero3.max_reuse_distance` | 浮点数 | 1e9 | 参数重用距离 |
| `deepspeed.overlap_comm` | 布尔 | true | 通信和计算重叠 |
| `deepspeed.contiguous_gradients` | 布尔 | true | 连续梯度内存 |

---

## 4. 实现逻辑说明

### 4.1 模型加载流程

```python
def load_model(model_path, training_config):
    # 1. 从config.json检测模型类型
    model_type = detect_model_type(model_path)
    #    - 读取config.json，查找"model_type"字段
    #    - 边缘情况回退到基于路径的检测

    # 2. 选择合适的处理器
    handler = HANDLERS[model_type](config)
    #    - 每个处理器了解特定模型的特性
    #    - 返回合适的分词器和模型类

    # 3. 加载分词器
    tokenizer = handler.load_tokenizer(model_path)
    #    - LLaMA: use_fast=False（已知的transformers问题）
    #    - Baichuan: 自动检测v1 vs v2
    #    - 其他：标准加载

    # 4. 配置模型优化
    config.use_flash_attention = True  # 如果支持
    config.use_fused_rms_norm = True   # 如果支持
    config.gradient_checkpointing = ...

    # 5. 加载模型并应用优化
    model = handler.load_model(model_path, training_config)
    #    - 设置torch_dtype（bf16/fp16/fp32）
    #    - 使用low_cpu_mem_usage=True
    #    - 应用模型特定的补丁
```

### 4.2 数据处理流程

```python
def process_data(data_path, tokenizer, template):
    # 1. 检查缓存
    cache_dir = generate_cache_path(config_hash)
    if cache_exists(cache_dir):
        return load_from_cache(cache_dir)

    # 2. 加载原始数据
    dataset = load_dataset("json", data_path)

    # 3. 应用模板并分词
    for example in dataset:
        # 处理不同格式：
        # - instruction/input/output
        # - messages（对话）
        # - text（预格式化）
        # - input/output

        prompt = template.format(...)
        response = example["output"]

        # 分词，对Baichuan特殊处理
        if model_type == "baichuan":
            use_special_tokens(user_token, assistant_token)

        # 创建标签（mask掉prompt，只在response上训练）
        labels = [IGNORE_INDEX] * len(prompt_tokens) + response_tokens

    # 4. 过滤超长序列
    dataset = dataset.filter(lambda x: len(x["input_ids"]) <= max_length)

    # 5. 保存缓存
    save_to_cache(dataset, cache_dir)
```

### 4.3 DeepSpeed配置动态生成

与原实现使用静态JSON文件不同，本脚本**动态生成**DeepSpeed配置：

```python
def generate_deepspeed_config(ds_config, training_config):
    config = {
        "bf16": {"enabled": "auto" if training_config.bf16 else False},
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": "auto",  # 从training_args获取
                "betas": "auto",
                ...
            }
        },
        "zero_optimization": {
            "stage": ds_config.zero_stage,
            # 根据stage应用特定设置
        }
    }

    # 保存为临时文件供transformers使用
    with open(temp_path, "w") as f:
        json.dump(config, f)
    return temp_path
```

**优势**：
- 无需维护多个JSON文件
- 自动与训练超参数同步
- 通过YAML轻松修改

### 4.4 训练循环

```python
def train():
    # 1. 设置
    apply_platform_overrides()  # 如果是ai_platform
    setup_logging()
    setup_wandb()

    # 2. 加载
    model, tokenizer = load_model()
    data_module = prepare_data()

    # 3. 配置
    training_args = create_training_args()
    callbacks = [SpeedMonitorCallback(), CheckpointRecoveryCallback()]

    # 4. 检查是否需要恢复
    if checkpoint_exists(output_dir):
        resume_from_checkpoint = latest_checkpoint

    # 5. 创建训练器并开始训练
    trainer = Trainer(model, args, callbacks, **data_module)
    result = trainer.train(resume_from_checkpoint=...)

    # 6. 保存
    trainer.save_model()
    trainer.save_state()
```

---

## 5. 特殊处理说明

本节记录与标准HuggingFace训练不同的重要实现细节，或有特定要求的部分。

### 5.1 模型类型自动检测

**位置**：`AutoModelHandler.detect_model_type()`

脚本通过读取 `config.json` 自动检测模型架构：

```python
def detect_model_type(model_path):
    config = load(os.path.join(model_path, "config.json"))
    model_type = config.get("model_type", "").lower()

    # 回退到基于路径的检测
    if not model_type:
        model_name = config.get("_name_or_path", "").lower()
        if "baichuan" in model_name:
            return "baichuan"
        elif "qwen2" in model_name:
            return "qwen2"
        # ... 等等
```

**重要性**：不同模型需要不同的加载流程、分词器和优化。自动检测消除了手动配置的需要。

### 5.2 Flash Attention自动启用

**位置**：各`Handler.load_model()`方法

当前支持的模型启用Flash Attention的方式：

| 模型 | 方法 | 配置字段 |
|------|--------|--------------|
| Qwen3 | 原生FA2 | `config._attn_implementation = "flash_attention_2"` |
| DeepSeek | 原生FA2 | `config._attn_implementation = "flash_attention_2"` |

**重要性**：Flash Attention显著加速训练并减少显存占用。

### 5.3 数据缓存失效机制

**位置**：`DataProcessor._get_cache_dir()`

缓存目录包含配置的hash：

```python
def _get_cache_dir(self):
    desc = f"""Supervised Dataset
Data file: {train_path}
SFT type: {sft_type}
Max length: {max_length}
Concat: {concat_to_max_length}
Share KV cache: {share_kv_cache}
"""
    desc_hash = md5(desc.encode()).hexdigest()
    return os.path.join(cache_dir, data_name, desc_hash)
```

**重要性**：更改任何预处理参数都会使缓存失效，确保需要时重新处理数据。这防止了因缓存过期导致的隐蔽bug。

### 5.4 标签掩码

**位置**：`DataProcessor._tokenize_example()`

对于指令微调，只有response部分应该计算loss：

```python
# 分别对prompt和response分词
prompt_tokens = tokenizer.encode(prompt, ...)
response_tokens = tokenizer.encode(response, ...)

# 构建input_ids和labels
input_ids = prompt_tokens + response_tokens + [eos]

# 用IGNORE_INDEX (-100) mask掉prompt
labels = [IGNORE_INDEX] * len(prompt_tokens) + response_tokens + [eos]
```

**重要性**：在prompt上训练会导致模型学习生成指令而不是回答，影响性能。

### 5.5 KV Cache共享要求

**位置**：`train.py` 主训练循环

当设置 `data.share_kv_cache: true` 时：

```python
# 要求检查：
if per_device_batch_size != 1 and num_prompts != 1:
    raise Error("多prompt不支持batch_size > 1")

if gradient_checkpointing:
    raise Error("KV cache共享与梯度检查点不兼容")
```

**重要性**：KV Cache共享要求batch中所有样本共享相同的prompt前缀。混合不同prompt会导致缓存未命中和错误结果。

### 5.6 自动检查点恢复

**位置**：`CheckpointRecoveryCallback`

```python
def on_train_begin(self, args, state, control, **kwargs):
    checkpoint_dirs = list(Path(output_dir).glob("checkpoint-*"))
    if checkpoint_dirs:
        latest = max(checkpoint_dirs, key=lambda p: int(p.name.split("-")[-1]))
        logging.info(f"发现检查点: {latest}")
```

**重要性**：训练可能中断（OOM、抢占等）。自动恢复确保从上次的检查点继续，无需手动干预。

---

## 6. 平台适配说明

### 6.1 本地 vs AI平台

| 特性 | 本地 (`platform: local`) | AI平台 (`platform: ai_platform`) |
|---------|---------------------------|--------------------------------------|
| 路径 | 从配置文件 | 从环境变量 |
| 依赖安装 | 手动 | 自动（关键包） |
| WandB项目 | 从配置 | 从MODEL_NAME环境变量 |
| 分布式 | 手动torchrun | 平台管理 |
| 存储 | 本地文件系统 | 分布式存储 |

### 6.2 环境变量映射

当 `platform: "ai_platform"` 时：

```python
def apply_platform_overrides(self):
    env_mappings = {
        "model.name_or_path": "BASE_MODEL_PATH",
        "logging.output_dir": "DATA_OUTPUT_DIR",
        "data.cache_dir": "DATA_CACHE_DIR",
        "logging.tensorboard_dir": "TENSORBOARD_LOG_DIR",
    }

    for config_path, env_var in env_mappings.items():
        if env_var in os.environ:
            set_config_value(config_path, os.environ[env_var])
```

### 6.3 平台特定包安装

```python
def _install_platform_packages(self):
    packages = ["transformers_stream_generator"]
    for pkg in packages:
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
```

**注意**：这只安装可能不在基础镜像中的关键包。其他依赖应在平台环境中。

---

## 7. 扩展指南

### 7.1 添加新模型支持

要添加对新模型架构的支持：

```python
# 在 model_utils.py 中创建新的处理器类
class NewModelHandler(ModelHandler):
    def load_tokenizer(self, model_path):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def load_model(self, model_path, training_config):
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

        # 如果支持，启用Flash Attention
        config._attn_implementation = "flash_attention_2"

        dtype = torch.bfloat16 if training_config.bf16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_path, config=config, torch_dtype=dtype,
            low_cpu_mem_usage=True, trust_remote_code=True
        )
        return model

# 在AutoModelHandler.HANDLERS中注册
AutoModelHandler.HANDLERS = {
    ...
    "newmodel": NewModelHandler,
}

# 如有需要，更新模型类型检测
def detect_model_type(cls, model_path):
    ...
    elif "newmodel" in model_name:
        return "newmodel"
```

### 7.2 添加新对话模板

```python
# 在 data_utils.py 中创建模板类
class CustomTemplate(PromptTemplate):
    def format_instruction(self, instruction, input_text=""):
        if input_text:
            return f"指令: {instruction}\n输入: {input_text}\n输出: "
        return f"指令: {instruction}\n输出: "

    def format_conversation(self, messages):
        result = ""
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")
            result += f"{role.upper()}: {content}\n"
        return result

# 在TEMPLATES中注册
TEMPLATES = {
    ...
    "custom": CustomTemplate,
}

# 在配置中使用
model:
  sft_type: "custom"
```

### 7.3 添加新回调

```python
# 在 train.py 中创建回调类
class CustomCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 100 == 0:
            logging.info(f"自定义回调在步骤 {state.global_step}")
        return control

# 添加到LLMTrainer.train()中的回调列表
callbacks = [
    SpeedMonitorCallback(),
    CheckpointRecoveryCallback(),
    CustomCallback(),  # <-- 添加在这里
]
```

---

## 8. 故障排查

### 8.1 显存不足 (OOM)

**解决方案**（按顺序尝试）：

1. **启用梯度检查点**：
   ```yaml
   model:
     optimization:
       gradient_checkpointing: true
   ```

2. **减小批次大小**：
   ```yaml
   training:
     per_device_batch_size: 1
     gradient_accumulation_steps: 8  # 保持有效批次大小
   ```

3. **使用DeepSpeed Zero-3**：
   ```yaml
   deepspeed:
     zero_stage: 3
   ```

4. **减小最大序列长度**：
   ```yaml
   model:
     max_length: 2048  # 而不是4096
   ```

### 8.2 训练速度慢

**检查清单**：

- [ ] Flash Attention已启用？检查日志确认
- [ ] TF32已启用？（仅Ampere GPU）
  ```yaml
  training:
    tf32: true
  ```
- [ ] 数据加载瓶颈？增加工作进程：
  ```yaml
  data:
    preprocessing_num_workers: 16
  ```
- [ ] GPU利用率低？尝试数据拼接：
  ```yaml
  data:
    concat_to_max_length: true
  ```

### 8.3 检查点无法恢复

**可能原因**：

1. **错误的output_dir**：确保output_dir与之前运行一致
2. **检查点被删除**：检查`save_total_limit`是否设置过低
3. **检查点损坏**：检查日志中的加载错误

**调试**：
```python
# 检查存在哪些检查点
import pathlib
checkpoints = list(pathlib.Path(output_dir).glob("checkpoint-*"))
print(f"发现检查点: {checkpoints}")
```

### 8.4 分词错误

**自定义token**：
- 如果数据包含词汇表中没有的特殊token，训练前添加它们：
  ```python
  tokenizer.add_special_tokens({"additional_special_tokens": ["<custom>"]})
  model.resize_token_embeddings(len(tokenizer))
  ```

### 8.5 数据格式问题

**期望格式**：

1. **指令格式**（用于 `sft_type: alpaca`）：
   ```json
   {"instruction": "...", "input": "...", "output": "..."}
   ```

2. **对话格式**：
   ```json
   {"messages": [
     {"role": "system", "content": "..."},
     {"role": "user", "content": "..."},
     {"role": "assistant", "content": "..."}
   ]}
   ```

3. **简单格式**：
   ```json
   {"input": "...", "output": "..."}
   ```

**调试**：
```python
# 检查前几条样本
from datasets import load_dataset
ds = load_dataset("json", data_path="train.json")["train"]
print(ds[0])
```

### 8.6 分布式训练问题

**torchrun不工作**：
- 确保所有节点可以访问彼此的指定端口
- 检查防火墙设置
- 验证所有节点PyTorch版本相同

**启动时卡住**：
- 通常表示master地址/端口问题
- 尝试显式设置：
  ```bash
  export MASTER_ADDR=192.168.1.100
  export MASTER_PORT=29500
  ```

**GPU利用率不均**：
- 序列长度不同导致，这是正常的
- 启用 `concat_to_max_length` 来平衡负载

---

## 附录A：数据格式示例

### Alpaca格式
```json
{
  "instruction": "解释机器学习的概念。",
  "input": "",
  "output": "机器学习是人工智能的一个子集..."
}
```

### 对话格式
```json
{
  "messages": [
    {"role": "system", "content": "你是一个有帮助的助手。"},
    {"role": "user", "content": "法国的首都是什么？"},
    {"role": "assistant", "content": "法国的首都是巴黎。"}
  ]
}
```

### Qwen3/Deepseek格式
```json
{
  "messages": [
    {"role": "system", "content": "你是一个有帮助的助手。"},
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
  ]
}
```
（Qwen3会使用 `<|im_start|>`/`<|im_end|>`，Deepseek使用 `<|User|>`/`<|Assistant|>`）

---

## 附录B：性能调优指南

### 小模型 (7B-13B)

8x A100 40GB推荐配置：
```yaml
training:
  per_device_batch_size: 4
  gradient_accumulation_steps: 2
deepspeed:
  zero_stage: 2
```

### 大模型 (65B-70B)

8x A100 80GB推荐配置：
```yaml
training:
  per_device_batch_size: 1
  gradient_accumulation_steps: 8
model:
  optimization:
    gradient_checkpointing: true
deepspeed:
  zero_stage: 3
```

### MoE模型 (DeepSeek)

```yaml
model:
  optimization:
    use_moe_parallel: true  # 启用专家并行
deepspeed:
  zero_stage: 2  # MoE并行与Zero-3不兼容
```

---

## 附录C：从原流水线迁移

### run_pipeline.sh 参数映射

| Shell变量 | YAML路径 |
|----------------|-----------|
| `model_name_or_path` | `model.name_or_path` |
| `epochs` | `training.num_epochs` |
| `per_device_train_batch_size` | `training.per_device_batch_size` |
| `gradient_accumulation_steps` | `training.gradient_accumulation_steps` |
| `lr` | `training.learning_rate` |
| `max_length` | `model.max_length` |
| `deepspeed_zero_stage` | `deepspeed.zero_stage` |
| `train_data_path` | `data.train_path` |
| `output_dir` | `logging.output_dir` |
| `prompt` | `model.sft_type` |
| `gradient_checkpointing` | `model.optimization.gradient_checkpointing` |
| `concat_data_to_max_length` | `data.concat_to_max_length` |
| `mix_up_epoch_data` | `data.mix_up_epochs` |

### 主要区别

1. **没有shell脚本**：直接执行Python
2. **单一配置**：所有参数在一个YAML文件中
3. **动态DeepSpeed**：无需静态JSON文件
4. **显式平台**：使用`platform`字段而不是环境检测
5. **模型自动检测**：无需指定模型类型

---

*文档版本：2.0*
*最后更新：2026-03-06*
