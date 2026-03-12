#!/bin/bash
#
# LLM训练启动脚本
#
# 用法:
#   ./run_train.sh --task <任务名称> [选项]
#
# 示例:
#   ./run_train.sh --task my-task                    # 使用所有可用GPU
#   ./run_train.sh --task my-task --devices 0        # 指定使用GPU 0
#   ./run_train.sh --task my-task --devices 0,1,2    # 指定使用GPU 0,1,2
#   ./run_train.sh --task my-task --devices 0,3      # 指定使用GPU 0和3
#   ./run_train.sh --task my-task --platform ai      # 在AI平台运行
#

set -x

echo ""
echo "开始训练..."

# 获取脚本所在目录（项目根目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS_DIR="${SCRIPT_DIR}/train/tasks"
TRAIN_SCRIPT="${SCRIPT_DIR}/train/train.py"

# 显示帮助信息
show_help() {
    cat << EOF
LLM训练启动脚本

用法: ./run_train.sh --task <任务名称> [选项]

选项:
    --task NAME          任务名称 (train/tasks/目录下的任务文件夹名)
    --devices IDS        指定GPU设备ID,如 "0" 或 "0,1,2" (默认: 自动检测所有)
    --platform TYPE      平台类型: local 或 ai (默认: local)
    --install-deps       启动前安装依赖 (AI平台会自动安装)
    --help, -h           显示此帮助信息

示例:
    ./run_train.sh --task qwen3-sft                    # 使用所有可用GPU
    ./run_train.sh --task qwen3-sft --devices 0        # 使用GPU 0
    ./run_train.sh --task qwen3-sft --devices 0,1,2    # 使用GPU 0,1,2
    ./run_train.sh --task qwen3-sft --platform ai      # AI平台模式 (自动安装依赖)

EOF
}

# 解析参数
TASK_NAME=""
DEVICES=""
PLATFORM="local"
INSTALL_DEPS=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            show_help
            exit 0
            ;;
        --task)
            TASK_NAME="$2"
            shift 2
            ;;
        --devices)
            DEVICES="$2"
            shift 2
            ;;
        --platform)
            PLATFORM="$2"
            shift 2
            ;;
        --install-deps)
            INSTALL_DEPS=1
            shift
            ;;
        -*)
            echo "错误: 未知选项 $1"
            show_help
            exit 1
            ;;
        *)
            echo "错误: 多余参数 $1"
            show_help
            exit 1
            ;;
    esac
done

# 安装依赖（如果需要）
if [[ "$INSTALL_DEPS" -eq 1 || "$PLATFORM" == "ai" ]]; then
    echo ""
    echo "检测并安装依赖..."
    # 自动检测 Python 版本 (cp310 或 cp311)
    PYTHON_VERSION=$(python -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')
    echo "检测到 Python 版本: $PYTHON_VERSION"
    bash "${SCRIPT_DIR}/install_deps.sh" "$PYTHON_VERSION"
    echo "依赖安装完成"
fi

echo ""
echo "参数解析完成"
echo "TASK_NAME=${TASK_NAME}"
echo "DEVICES=${DEVICES}"
echo "PLATFORM=${PLATFORM}"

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

# 设置平台变量
if [[ "$PLATFORM" == "ai" ]]; then
    export PLATFORM="ai_platform"
    echo "模式: AI平台"
else
    export PLATFORM="local"
    echo "模式: 本地"
fi

# 切换到任务目录
echo "切换目录前: $(pwd)"
cd "$TASK_DIR"
echo "切换目录后: $(pwd)"

# 处理GPU设备选择
echo "开始检测GPU设备..."
if [[ -z "$DEVICES" ]]; then
    # 未指定，自动检测所有可用GPU
    echo "未指定DEVICES，尝试检测GPU..."
    if command -v nvidia-smi &> /dev/null; then
        echo "nvidia-smi 可用"
        NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l) || NUM_GPUS=0
        echo "检测到 ${NUM_GPUS} 个GPU"
        # 生成设备列表 0,1,2...
        DEVICES=$(seq -s ',' 0 $((NUM_GPUS - 1)))
    else
        echo "警告: 无法检测GPU，使用CPU"
        NUM_GPUS=0
        DEVICES=""
    fi
else
    # 统计指定的GPU数量
    NUM_GPUS=$(echo "$DEVICES" | tr ',' '\n' | wc -l)
fi

# 设置CUDA_VISIBLE_DEVICES
if [[ -n "$DEVICES" ]]; then
    export CUDA_VISIBLE_DEVICES="$DEVICES"
    echo "使用GPU设备: ${DEVICES} (共${NUM_GPUS}张)"
else
    echo "使用设备: CPU"
fi
echo "=========================================="

# 设置分布式参数（AI平台会提供这些环境变量）
if [[ -z "${NNODES+x}" ]]; then
    NNODES=1
fi
if [[ -z "${NODE_RANK+x}" ]]; then
    NODE_RANK=0
fi
if [[ -z "${MASTER_ADDR+x}" ]]; then
    MASTER_ADDR="localhost"
fi
if [[ -z "${MASTER_PORT+x}" ]]; then
    MASTER_PORT=12375
fi

# 构建训练命令
echo ""
echo "准备启动训练..."
echo "NUM_GPUS=${NUM_GPUS}"
echo "TRAIN_SCRIPT=${TRAIN_SCRIPT}"
echo "CONFIG_FILE=${CONFIG_FILE}"
echo "当前目录=$(pwd)"
echo "检查训练脚本是否存在: $(ls -la "${TRAIN_SCRIPT}" 2>/dev/null || echo '不存在')"

if [[ "$NUM_GPUS" -gt 1 ]]; then
    # 多卡训练
    torchrun \
        --nnodes="${NNODES}" \
        --nproc_per_node="${NUM_GPUS}" \
        --node_rank="${NODE_RANK}" \
        --master_addr="${MASTER_ADDR}" \
        --master_port="${MASTER_PORT}" \
        "${TRAIN_SCRIPT}" \
        --config "${CONFIG_FILE}"
elif [[ "$NUM_GPUS" -eq 1 ]]; then
    # 单卡训练
    python "${TRAIN_SCRIPT}" \
        --config "${CONFIG_FILE}"
else
    # CPU训练
    python "${TRAIN_SCRIPT}" \
        --config "${CONFIG_FILE}"
fi
TRAIN_EXIT_CODE=$?
echo ""
echo "训练进程退出码: ${TRAIN_EXIT_CODE}"

echo ""
echo "训练任务完成: ${TASK_NAME}"
exit ${TRAIN_EXIT_CODE}
