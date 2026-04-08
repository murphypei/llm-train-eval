# LLM 训练与评测框架

基于 Transformers + DeepSpeed 的大模型微调与评测框架，支持 Qwen3 和 DeepSeek 模型。

## 项目结构

```
llm-train-eval/
├── train/                  # 训练模块
│   ├── train.py            # 训练入口
│   ├── config.py           # 配置管理
│   ├── model_utils.py      # 模型加载
│   ├── data_utils.py       # 数据处理
│   ├── merge_lora.py       # LoRA 权重合并
│   └── tasks/              # 训练任务配置
│
├── evaluate/               # 评测模块
│   └── ...
│
├── run_train.sh            # 训练启动脚本
├── run_eval.sh             # 评测启动脚本
├── install_deps.sh         # 依赖安装脚本
└── requirements.txt        # 依赖版本
```

## 快速开始

### 1. 安装依赖

```bash
bash install_deps.sh
```

或手动安装：

```bash
pip install -r requirements.txt
```

**注意**：训练环境为离线环境，依赖通过 `install_deps.sh` 从本地 whl 文件安装。

### 2. 启动训练

```bash
# 使用所有可用 GPU
./run_train.sh --task chat

# 指定 GPU
./run_train.sh --task chat --devices 0,1

# AI 平台模式
./run_train.sh --task chat --platform ai
```

### 3. 合并 LoRA 权重

```bash
python train/merge_lora.py \
    --base_model /path/to/base_model \
    --lora_model /path/to/lora \
    --output /path/to/output
```

### 4. 模型评测

```bash
./run_eval.sh --task <task_name>
```

## 训练配置

配置文件位于 `train/tasks/<task_name>/config.yaml`：

```yaml
# 模型配置
model:
  name_or_path: "/path/to/model"     # 模型路径
  sft_type: "qwen3"                   # 模板类型: qwen3 / deepseek
  max_length: 4096                    # 最大序列长度
  optimization:
    use_flash_attention: true         # Flash Attention 加速
    gradient_checkpointing: false     # 梯度检查点

# 数据配置
data:
  train_path: "/path/to/train.json"   # 训练数据
  eval_path: "/path/to/eval.json"     # 评估数据 (可选)
  cache_dir: "./data_cache"           # 预处理缓存目录

# 训练配置
training:
  num_epochs: 3                       # 训练轮数
  per_device_batch_size: 2            # 每卡批次大小
  gradient_accumulation_steps: 4      # 梯度累积
  learning_rate: 2e-5                 # 学习率
  bf16: true                          # BF16 混合精度
  save_steps: 500                     # 保存频率
```

### 数据格式

支持 JSON/JSONL 格式：

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

## 环境约束

| 组件 | 版本 |
|------|------|
| Python | 3.10 / 3.11 |
| PyTorch | 2.6.0+cu118 |
| CUDA | 11.8 |
| Transformers | 5.3.0 |
| DeepSpeed | 0.18.7 |
| Flash Attention | 2.7.2 |

**新增依赖**：需更新 `requirements.txt` 和 `install_deps.sh`，并在本地测试验证。

## 详细文档

- [训练模块文档](train/README.md)
- [评测模块文档](evaluate/README.md)

---

*最后更新：2026-04-08*
