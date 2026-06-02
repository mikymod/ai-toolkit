#!/usr/bin/env bash
# AMD ROCm Setup Script for AI Toolkit
# Run this on an AMD GPU system with ROCm installed to set up the environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo ""
echo "================================================"
echo "  AI Toolkit - AMD ROCm Setup"
echo "================================================"
echo ""

# Detect ROCm
if [ ! -d "/opt/rocm" ] && [ -z "${ROCM_PATH:-}" ]; then
    echo "ERROR: ROCm not found at /opt/rocm and ROCM_PATH not set."
    echo "Please install ROCm first: https://rocm.docs.amd.com/en/latest/deploy/linux/quick_start.html"
    exit 1
fi

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
echo "ROCm found at: $ROCM_PATH"
echo "ROCm version: $(cat $ROCM_PATH/.info/version 2>/dev/null || echo 'unknown')"

# Get Python version
PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "Using Python: $($PYTHON_BIN --version)"

# Detect if we need a virtual environment
USE_VENV=false
if [ -d "$SCRIPT_DIR/.venv" ]; then
    echo "Virtual environment found at $SCRIPT_DIR/.venv"
    USE_VENV=true
    PIP="$SCRIPT_DIR/.venv/bin/pip"
    PYTHON="$SCRIPT_DIR/.venv/bin/python3"
else
    PIP="pip3"
    PYTHON="$PYTHON_BIN"
fi

# Step 1: Install PyTorch with ROCm support
echo ""
echo "Step 1: Installing PyTorch with ROCm support..."
echo "This replaces the NVIDIA CUDA PyTorch with the ROCm build."

# Determine ROCm version for PyTorch wheel index
ROCM_MAJOR=$(cat $ROCM_PATH/.info/version 2>/dev/null | cut -d. -f1 || echo "7")
ROCM_MINOR=$(cat $ROCM_PATH/.info/version 2>/dev/null | cut -d. -f2 || echo "0")

# PyTorch uses rocmX.Y naming for wheel indices
# For ROCm 7.x, use rocm7.0
# For ROCm 6.x, use rocm6.x
# For ROCm 7.x, use same major wheel index
# PyTorch wheels match major ROCm version (e.g., rocm7.2 for system ROCm 7.2.x)
ROCM_MAJOR_VER="${ROCM_MAJOR}.${ROCM_MINOR}"

echo "PyTorch ROCm wheel index: rocm${ROCM_MAJOR_VER}"

$PIP install --no-cache-dir \
    torch torchvision torchaudio \
    --index-url "https://download.pytorch.org/whl/rocm${ROCM_MAJOR_VER}"

# Step 2: Install requirements with ROCm-compatible packages
echo ""
echo "Step 2: Installing AI Toolkit requirements (ROCm-compatible)..."
$PIP install --no-cache-dir -r "$SCRIPT_DIR/requirements_rocm.txt"

# Step 3: Verify installation
echo ""
echo "Step 3: Verifying installation..."
$PYTHON -c "
import torch
print(f'PyTorch version: {torch.__version__}')
if hasattr(torch.version, 'hip') and torch.version.hip is not None:
    print(f'HIP version: {torch.version.hip}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('WARNING: No GPU detected by PyTorch!')
    print('Check that ROCm is properly installed and the user is in the render/video groups.')
    print('Run: sudo usermod -a -G render,video \$USER  (then log out and back in)')
"

echo ""
echo "================================================"
echo "  Setup complete!"
echo ""
echo "  To enable experimental flash attention on AMD:"
echo "    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1"
echo ""
echo "  Run AI Toolkit with:"
echo "    python3 run.py config/your_config.yaml"
echo "================================================"
