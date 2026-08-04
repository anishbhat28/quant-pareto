#!/usr/bin/env bash
# Reproduce the quant-pareto benchmark sweep from a fresh environment.
#
# Prerequisites:
#   - CUDA-capable GPU (this study used a single A100)
#   - Python 3.10 or 3.12
#   - HuggingFace account with access to meta-llama/Llama-3.2-1B
#     (set HF_TOKEN environment variable, or log in via `huggingface-cli login`)
#
# Usage:
#   HF_TOKEN=hf_xxx bash run_sweep.sh
#
# Outputs land in results/*.json.

set -euo pipefail

# Install pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Uninstall torchvision (conflicts with pinned torch version and unused here)
pip uninstall -y torchvision 2>/dev/null || true

# Login to HuggingFace if HF_TOKEN provided
if [ -n "${HF_TOKEN:-}" ]; then
    python -c "from huggingface_hub import login; login(token='$HF_TOKEN')"
fi

# Verify GPU
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'"

# Run each config
echo "=== Running FP16 baseline ==="
python -m scripts.run_config fp16

echo "=== Running INT8 (bitsandbytes) ==="
python -m scripts.run_config int8

echo "=== Running AWQ INT4 (Instruct variant) ==="
python -m scripts.run_config awq_int4

echo "=== Running NF4 INT4 (bitsandbytes) ==="
python -m scripts.run_config nf4_int4

# Generate plots
echo "=== Generating Pareto plots ==="
python -m scripts.make_plots

echo "=== Done. Results in results/, plots in plots/. ==="
