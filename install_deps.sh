#!/bin/bash
# 离线安装脚本：PyTorch 2.6.0 + CUDA 11.8 + Flash Attention 2.7.2

set -eux

WHL_FILE_DIR="/apps/dat/nlp/murphy.pei/files"

# 1. 先安装 NVIDIA CUDA 依赖库
pip install  {WHL_FILE_DIR}/nvidia_cuda_runtime_cu11-11.8.89-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_cuda_nvrtc_cu11-11.8.89-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_cuda_cupti_cu11-11.8.87-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_cublas_cu11-11.11.3.6-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_cufft_cu11-10.9.0.58-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_curand_cu11-10.3.0.86-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_cusolver_cu11-11.4.1.48-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_cusparse_cu11-11.7.5.86-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_nvtx_cu11-11.8.86-py3-none-manylinux1_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_nccl_cu11-2.21.5-py3-none-manylinux2014_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/nvidia_cudnn_cu11-9.1.1.17-py3-none-manylinux2014_x86_64.whl --no-deps

# 2. 安装 Triton 编译器后端
pip install  {WHL_FILE_DIR}/triton-3.2.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl --no-deps

# 3. 安装 PyTorch 核心
pip install  {WHL_FILE_DIR}/torch-2.6.0+cu118-cp310-cp310-linux_x86_64.whl --no-deps

# 4. 安装 PyTorch 配套库
pip install  {WHL_FILE_DIR}/torchvision-0.21.0+cu118-cp310-cp310-linux_x86_64.whl --no-deps
pip install  {WHL_FILE_DIR}/torchaudio-2.6.0+cu118-cp310-cp310-linux_x86_64.whl --no-deps

# 5. 最后安装 Flash Attention
pip install  {WHL_FILE_DIR}/flash_attn-2.7.2.post1+cu11torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl --no-deps

echo "✅ 所有包安装完成！"