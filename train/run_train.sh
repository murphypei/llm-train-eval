#!/bin/bash
#
# LLM训练启动脚本
#
# 用法:
#   ./run_train.sh <任务名称> [选项]
#
# 示例:
#   ./run_train.sh my-task                    # 单卡训练
#   ./run_train.sh my-task --multi-gpu        # 单机多卡训练 (自动检测GPU数)
#   ./run_train.sh my-task --gpus 4           # 指定4张GPU
#   ./run_train.sh my-task --platform ai      # 在AI平台运行
#

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS_DIR="${SCRIPT_DIR}/tasks"

# 显示帮助信息
show_help() {
    cat << EOF
LLM训练启动脚本

用法: ./run_train.sh <任务名称> [选项]

参数:
    任务名称              tasks/目录下的任务文件夹名

选项:
    --multi-gpu, -m      启用单机多卡训练 (自动检测可用GPU数)
    --gpus N, -g N       指定使用N张GPU (默认: 自动检测)
    --platform TYPE      平台类型: local 或 ai (默认: local)
    --help, -h           显示此帮助信息

示例:
    ./run_train.sh qwen3-sft                    # 单卡训练
    ./run_train.sh qwen3-sft --multi-gpu        # 多卡训练
    ./run_train.sh qwen3-sft -g 4               # 使用4张GPU
    ./run_train.sh qwen3-sft --platform ai      # AI平台模式

EOF
}

# 解析参数
TASK_NAME=""
MULTI_GPU=false
NUM_GPUS=""
PLATFORM="local"

while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            show_help
            exit 0
            ;;
        --multi-gpu|-m)
            MULTI_GPU=true
            shift
            ;;
        --gpus|-g)
            NUM_GPUS="$2"
            MULTI_GPU=true
            shift 2
            ;;
        --platform)
            PLATFORM="$2"
            shift 2
            ;;
        -*)
            echo "错误: 未知选项 $1"
            show_help
            exit 1
            ;;
        *)
            if [[ -z "$TASK_NAME" ]]; then
                TASK_NAME="$1"
            else
                echo "错误: 多余参数 $1"
                show_help
                exit 1
            fi
            shift
            ;;
    esac
done

# 检查任务名称
if [[ -z "$TASK_NAME" ]]; then
    echo "错误: 请指定任务名称"
    show_help
    exit 1
fi

# 检查任务目录是否存在
TASK_DIR="${TASKS_DIR}/${TASK_NAME}"
if [[ ! -d "$TASK_DIR" ]]; then
    echo "错误: 任务目录不存在: ${TASK_DIR}"
    echo ""
    echo "可用的任务:"
    ls -1 "$TASKS_DIR" 2>/dev/null | while read dir; do
        if [[ -d "${TASKS_DIR}/${dir}" ]]; then
            echo "  - ${dir}"
        fi
    done
    exit 1
fi

# 检查配置文件
CONFIG_FILE="${TASK_DIR}/config.yaml"
if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "错误: 配置文件不存在: ${CONFIG_FILE}"
    exit 1
fi

echo "=========================================="
echo "启动训练任务: ${TASK_NAME}"
echo "任务目录: ${TASK_DIR}"
echo "配置文件: ${CONFIG_FILE}"
echo "平台: ${PLATFORM}"
echo "=========================================="

# 切换到任务目录
cd "$TASK_DIR"

# 如果平台是ai，设置环境变量
if [[ "$PLATFORM" == "ai" ]]; then
    export PLATFORM="ai_platform"
    echo "模式: AI平台"
else
    export PLATFORM="local"
    echo "模式: 本地"
fi

# 构建训练命令
if [[ "$MULTI_GPU" == true ]]; then
    # 检测GPU数量
    if [[ -z "$NUM_GPUS" ]]; then
        if command -v nvidia-smi &> /dev/null; then
            NUM_GPUS=$(nvidia-smi -L | wc -l)
        else
            echo "警告: 无法检测GPU数量，默认使用1张"
            NUM_GPUS=1
        fi
    fi

    echo "使用GPU数量: ${NUM_GPUS}"
    echo "=========================================="

    # 使用torchrun启动多卡训练
    torchrun \
        --nproc_per_node="${NUM_GPUS}" \
        --nnodes=1 \
        --node_rank=0 \
        "${SCRIPT_DIR}/train.py" \
        --config "${CONFIG_FILE}"
else
    echo "使用设备: 单卡 (CPU或单GPU)"
    echo "=========================================="

    # 单卡训练
    python "${SCRIPT_DIR}/train.py" \
        --config "${CONFIG_FILE}"
fi

echo ""
echo "训练任务完成: ${TASK_NAME}"
