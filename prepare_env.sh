#!/bin/bash
# 根据 Qwen3 成功训练日志编写的环境安装脚本
# 只有两个离线包：causal-conv1d 和 flash-linear-attention
# 其余全部 pip 在线安装

set -e
set -x

# 离线文件目录
OFFLINE_DIR="/apps/dat/nlp/murphy.pei/files"

echo "=========================================="
echo "Qwen3 训练环境安装"
echo "离线目录: $OFFLINE_DIR"
echo "=========================================="

# ==========================================
# 1. 升级 pip
# ==========================================
pip install --upgrade pip setuptools wheel -i https://pypi.tuna.tsinghua.edu.cn/simple

# ==========================================
# 2. 安装 PyTorch 2.7.1 (CUDA 12.6)
# ==========================================
echo "=== 安装 PyTorch 2.7.1 ==="
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 -i https://pypi.tuna.tsinghua.edu.cn/simple

# ==========================================
# 3. 安装 Flash Attention 2.8.3
# ==========================================
echo "=== 安装 Flash Attention 2.8.3 ==="

FLASH_WHL="${OFFLINE_DIR}/flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
if [ -f "$FLASH_WHL" ]; then
    echo "安装离线 whl: $(basename $FLASH_WHL)"
    pip install "$FLASH_WHL" --no-deps
else
    echo "从 PyPI 安装 (需要编译)..."
    pip install flash-attn==2.8.3 --no-build-isolation -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

# ==========================================
# 4. 安装 causal-conv1d (离线 whl)
# ==========================================
echo "=== 安装 causal-conv1d (离线) ==="

CAUSAL_WHL="${OFFLINE_DIR}/causal_conv1d-1.6.0+cu12torch2.7cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
if [ -f "$CAUSAL_WHL" ]; then
    echo "安装离线 whl: $(basename $CAUSAL_WHL)"
    pip install "$CAUSAL_WHL" --no-deps
else
    echo "错误: 未找到 $CAUSAL_WHL"
    exit 1
fi

# ==========================================
# 5. 安装 flash-linear-attention (离线)
# ==========================================
echo "=== 安装 flash-linear-attention (离线) ==="

# 先安装 einops（flash-linear-attention 的依赖）
pip install einops -i https://pypi.tuna.tsinghua.edu.cn/simple

FLA_ZIP="${OFFLINE_DIR}/flash-linear-attention-0.4.2.zip"
if [ -f "$FLA_ZIP" ]; then
    rm -rf /tmp/flash-linear-attention
    unzip -o "$FLA_ZIP" -d /tmp/
    cd /tmp/flash-linear-attention*/
    pip install . --no-deps --no-build-isolation
    cd -
else
    echo "错误: 未找到 $FLA_ZIP"
    exit 1
fi

# ==========================================
# 6. 安装其他依赖
# ==========================================
echo "=== 安装其他依赖 ==="

pip install transformers==5.4.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install deepspeed==0.18.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install accelerate==1.13.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install peft==0.18.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install trl==0.28.0 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install qwen_vl_utils==0.0.14 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install liger-kernel==0.7.0 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install datasets==4.8.4 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install tokenizers==0.22.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install huggingface-hub==1.9.2 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install regex==2026.4.4 -i https://pypi.tuna.tsinghua.edu.cn/simple

# ==========================================
# 7. 验证
# ==========================================
echo ""
echo "=========================================="
echo "验证安装..."
echo "=========================================="

python << 'PYEOF'
import torch
import transformers
import deepspeed

try:
    import causal_conv1d
    causal_ok = True
except:
    causal_ok = False

try:
    import fla
    fla_ok = True
except:
    fla_ok = False

print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
print(f"Transformers: {transformers.__version__}")
print(f"DeepSpeed: {deepspeed.__version__}")
print(f"causal-conv1d: {'✓' if causal_ok else '✗'}")
print(f"flash-linear-attention: {'✓' if fla_ok else '✗'}")
print(f"GPU 可用: {torch.cuda.is_available()}")
PYEOF

echo ""
echo "=========================================="
echo "已安装包列表 (pip freeze):"
echo "=========================================="
pip freeze

echo ""
echo "✅ 安装完成！"
# sleep 2h