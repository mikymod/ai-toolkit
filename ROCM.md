# AMD ROCm Support

AI Toolkit now supports AMD GPUs via ROCm. All training features work on AMD hardware.

## Requirements

- **AMD GPU** with ROCm support (ROCm 6.0+, tested on 7.2)
- **ROCm installed** on the host system ([installation guide](https://rocm.docs.amd.com/en/latest/deploy/linux/quick_start.html))
- **Python 3.10+** (tested on 3.12, 3.14)

## Quick Start (Local)

```bash
# 1. Install ROCm PyTorch and all dependencies
bash setup_rocm.sh

# 2. (Optional) Enable experimental flash attention for better performance
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

# 3. Run AI Toolkit
python3 run.py config/your_config.yaml
```

## Docker

```bash
# Build the ROCm Docker image
docker build -f docker/Dockerfile.rocm -t aitoolkit-rocm .

# Run with ROCm device access
docker compose -f docker-compose.rocm.yml up -d
```

## Architecture-Specific Notes

### PyTorch ROCm Compatibility

PyTorch exposes the `torch.cuda` API through HIP on AMD GPUs, making most code
portable. The following APIs work transparently:

- `torch.cuda.is_available()` → `True` on ROCm
- `torch.cuda.empty_cache()` → Works
- `torch.cuda.Stream` / `torch.cuda.Event` → Works via HIP
- `torch.amp.autocast("cuda")` → Works
- `torch.backends.cuda.enable_*_sdp()` → Works

### What's Different on AMD

| Feature | NVIDIA (CUDA) | AMD (ROCm) |
|---------|--------------|------------|
| PyTorch wheel index | `cu128` (e.g.) | `rocm7.2` |
| Base Docker image | `nvidia/cuda:12.x` | `rocm/pytorch:rocm7.x` |
| Device reservation | `driver: nvidia` | `/dev/kfd` + `/dev/dri` |
| SageAttention | ✅ Supported | ❌ NVIDIA-only → falls back to SDP |
| CUDA Malloc Async | ✅ Enabled | ❌ Skipped automatically |
| Flash Attention | Via `flash_attn` pkg | Via PyTorch SDPA (built-in) |
| bitsandbytes | ✅ Supported | ✅ Supported (standard package) |
| Memory Manager | ✅ Optimized | ✅ Supported via HIP streams |

### Flash Attention on AMD

PyTorch's built-in SDP attention provides flash attention on AMD GPUs.
For experimental AOTriton-based flash/mem-efficient attention (better performance
on some models), set:

```bash
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
```

This is set by default in the ROCm Docker image and `docker-compose.rocm.yml`.

### GPU Architecture Compatibility

- **RDNA3** (gfx1100, gfx1101, gfx1102): Fully supported
- **RDNA 3.5** (gfx1150, gfx1151): Supported in ROCm 6.2+. **Use `dtype: fp16` — bfloat16 causes GPU hangs on RDNA 3.5.**
- **CDNA2/3** (MI200/MI300 series): Fully supported

If your GPU architecture is not auto-detected, you may need:
```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0  # Adjust to your GPU's gfx version
```

## Verified Models & Features

| Feature | Status |
|---------|--------|
| LoRA training | ✅ |
| Dreambooth fine-tuning | ✅ |
| Text encoder training | ✅ |
| Flux training | ✅ (with SDP fallback) |
| 8-bit optimizers (bitsandbytes) | ✅ |
| Memory-efficient layer bouncing | ✅ |
| Triton kernels (OmniGen2, etc.) | ✅ |
| SageAttention | ❌ (NVIDIA-only) |

## Troubleshooting

### Segfault on GPU tensor creation
PyTorch wheel version must match the system ROCm version. Check:
```bash
cat /opt/rocm/.info/version      # e.g., 7.2.3
python -c "import torch; print(torch.version.hip)"  # Should show matching major.minor
```
Use the correct wheel index: `https://download.pytorch.org/whl/rocmX.Y`

### "rocBLAS error: ... not supported" or similar
Your GPU architecture may need `HSA_OVERRIDE_GFX_VERSION`:
```bash
# For RDNA 3.5 (gfx1150) try:
export HSA_OVERRIDE_GFX_VERSION=11.5.0
# For RDNA 3 (gfx1100) try:
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

### Permission denied on /dev/kfd or /dev/dri
Add your user to the required groups:
```bash
sudo usermod -a -G render,video $USER
# Log out and back in
```

### bitsandbytes errors
The standard `bitsandbytes` package from PyPI (>=0.43.0) includes ROCm support
with bundled `libbitsandbytes_rocm*.so` libraries. No separate fork needed.
```
