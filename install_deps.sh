#!/bin/bash
# 离线安装脚本：PyTorch 2.7.0 + CUDA 11.8 + Flash Attention 2.8.3
# 使用方法: ./install_deps.sh [cp310|cp311]  默认为 cp311

set -x

# 获取脚本所在目录（必须在最开始获取）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 设置 Python 版本（默认为 cp311）
CP_VERSION="${1:-cp311}"

# 验证参数
if [[ "$CP_VERSION" != "cp310" && "$CP_VERSION" != "cp311" ]]; then
    echo "错误: 不支持的 Python 版本 '$CP_VERSION'，仅支持 cp310 或 cp311"
    exit 1
fi

echo "使用 Python 版本: $CP_VERSION"
echo "脚本目录: $SCRIPT_DIR"

WHL_FILE_DIR="/apps/dat/nlp/murphy.pei/files"

# 升级 pip
pip install --upgrade pip setuptools wheel -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

# 先安装 NVIDIA CUDA 依赖库（这些库与 Python 版本无关）
pip install ${WHL_FILE_DIR}/nvidia_cuda_nvrtc_cu11-11.8.89-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_cuda_cupti_cu11-11.8.87-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_cublas_cu11-11.11.3.6-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_cufft_cu11-10.9.0.58-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_curand_cu11-10.3.0.86-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_cusolver_cu11-11.4.1.48-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_cusparse_cu11-11.7.5.86-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_nvtx_cu11-11.8.86-py3-none-manylinux1_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_nccl_cu11-2.21.5-py3-none-manylinux2014_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/nvidia_cudnn_cu11-9.0.0.312-py3-none-manylinux2014_x86_64.whl --no-deps

# 安装 Triton 编译器后端
pip install ${WHL_FILE_DIR}/triton-3.3.0-${CP_VERSION}-${CP_VERSION}-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl --no-deps

# 安装 PyTorch 核心
pip install ${WHL_FILE_DIR}/torch-2.7.1+cu118-${CP_VERSION}-${CP_VERSION}-manylinux_2_28_x86_64.whl --no-deps

# 安装 PyTorch 配套库 (torch 2.7.1 对应版本)
pip install ${WHL_FILE_DIR}/torchvision-0.22.1+cu118-${CP_VERSION}-${CP_VERSION}-manylinux_2_28_x86_64.whl --no-deps
pip install ${WHL_FILE_DIR}/torchaudio-2.7.1+cu118-${CP_VERSION}-${CP_VERSION}-manylinux_2_28_x86_64.whl --no-deps

# 确保编译工具已安装
pip install setuptools wheel ninja packaging -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

# ==========================================
# 从源码编译安装 CUDA 扩展 (Qwen3.5 必需)
# ==========================================

echo "=== 开始从源码编译 CUDA 扩展 ==="

# 1. 安装 causal-conv1d (Qwen3.5 依赖)
if [ -f "${WHL_FILE_DIR}/causal-conv1d.zip" ]; then
    echo "编译安装 causal-conv1d..."
    cd /tmp
    unzip -o ${WHL_FILE_DIR}/causal-conv1d.zip -d /tmp/
    cd /tmp/causal-conv1d*
    pip install . --no-deps --no-build-isolation
    cd -
fi

# 2. 安装 Flash Attention 2.8.3 (CUDA 12 版本)
echo "安装 flash-attn 2.8.3..."
pip install ${WHL_FILE_DIR}/flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-${CP_VERSION}-${CP_VERSION}-linux_x86_64.whl --no-deps

# 3. 安装 flash-linear-attention >=0.4.2 (Qwen3.5 必需)
if [ -f "${WHL_FILE_DIR}/flash-linear-attention-0.4.2.zip" ]; then
    echo "编译安装 flash-linear-attention 0.4.2..."
    cd /tmp
    unzip -o ${WHL_FILE_DIR}/flash-linear-attention-0.4.2.zip -d /tmp/
    cd /tmp/flash-linear-attention-0.4.2
    pip install . --no-deps --no-build-isolation
    cd -
fi

echo "=== CUDA 扩展编译完成 ==="

# 安装其他依赖（使用清华镜像源）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pip install -r ${SCRIPT_DIR}/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

# 安装 transformers_stream_generator
pip install transformers_stream_generator -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

echo "✅ 所有包安装完成！"