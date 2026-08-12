# vLLM on WSL2 with AMD GPUs (ROCm / DXG)

This branch hardens ROCm platform detection for **WSL2/DXG**, where `amdsmi`
often cannot see the GPU even though HIP/PyTorch can.

## Why this exists

Upstream already has an open PR for a similar WSL detection fallback:
[vllm-project/vllm#38434](https://github.com/vllm-project/vllm/pull/38434).
Per vLLM's contribution policy, this work is published as a **fork branch**
instead of opening a duplicate PR for the same platform-detection problem.

This branch additionally provides:

- WSL + HIP fallback that also requires a visible CUDA/HIP device
- `VLLM_ROCM_GCN_ARCH` override
- `rocminfo` parsing when amdsmi/torch cannot report the gfx arch
- Unit tests and a short install-doc note

## Usage

```bash
# Optional if arch detection still fails (from `rocminfo | grep gfx`):
export VLLM_ROCM_GCN_ARCH=gfx1201

# Then run vLLM as usual with a ROCm/HIP PyTorch build.
```

## Detection order

**Platform:** `amdsmi` → (WSL only) HIP torch with `is_available()` / `device_count() > 0`

**GCN arch:** `VLLM_ROCM_GCN_ARCH` → `amdsmi` → `torch.cuda` → `rocminfo`

## Tests

```bash
.venv/bin/python -m pytest tests/platforms/test_rocm_wsl_detection.py -v --noconftest
```

## Fork

- Fork: <https://github.com/Soluchann/vllm>
- Branch: <https://github.com/Soluchann/vllm/tree/fix/rocm-wsl-platform-detection>

```bash
git clone -b fix/rocm-wsl-platform-detection https://github.com/Soluchann/vllm.git
```
