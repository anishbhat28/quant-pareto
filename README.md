# quant-pareto

Reproducible benchmarks characterizing the perplexity–throughput–memory Pareto for modern LLM quantization methods on Llama-3.2-1B, single A100.

![Pareto plots](plots/pareto.png)

## Summary

Four quantization configurations evaluated across four metrics: perplexity on WikiText-2, MMLU accuracy on a fixed 200-example subset, generation throughput at batch 1 and batch 8, and peak VRAM during forward pass.

**Headline findings on A100-80GB:**

- INT4 quality cost is small on a clean apples-to-apples comparison: NF4 vs FP16 shows +1.46 perplexity and identical MMLU (0.375 vs 0.370).
- Peak VRAM converges across INT4 methods at ~1.14 GB; on-disk model size differs (AWQ 0.53 GB, NF4 1.01 GB).
- Every quantization method here is slower than FP16 on A100 at batch 1. INT8 via `LLM.int8()` is worst (~4x regression) due to mixed-precision outlier extraction; INT4 methods give up ~40-50% throughput.
- This is an A100-specific throughput result. On memory-bandwidth-constrained hardware (mobile, edge, older GPUs), the picture is expected to reverse.

## Results

| Config | Base model | Peak VRAM (GB) | Model size (GB) | Perplexity | MMLU | tok/s b=1 | tok/s b=8 |
|--------|-----------|---------------:|----------------:|-----------:|-----:|----------:|----------:|
| FP16 | Llama-3.2-1B | 2.59 | 2.47 | 12.93 | 0.370 | 51.7 | 397.3 |
| INT8 (bitsandbytes dynamic) | Llama-3.2-1B | 1.62 | 1.50 | 13.12 | 0.365 | 12.2 | 97.3 |
| AWQ INT4 | Llama-3.2-1B-**Instruct** | 1.14 | 0.53 | 19.70 | 0.515 | 30.9 | 220.2 |
| NF4 INT4 (bitsandbytes) | Llama-3.2-1B | 1.14 | 1.01 | 14.39 | 0.375 | 26.9 | 163.6 |

### Notes on the AWQ row

Pre-quantized AWQ INT4 checkpoints for Llama-3.2-1B (base) were not available at time of study. The AWQ row uses [ciCic/llama-3.2-1B-Instruct-AWQ](https://huggingface.co/ciCic/llama-3.2-1B-Instruct-AWQ), which quantizes the Instruct variant. The MMLU jump (0.515 vs base 0.370) reflects Instruct tuning, not INT4 magic; the perplexity jump (19.70 vs base 12.93) reflects Instruct-on-WikiText-2 mismatch, not quantization degradation. The clean apples-to-apples INT4 comparison is FP16 vs NF4, both on the base model.

### Notes on GPTQ (excluded)

GPTQ INT4 was scoped for this study but excluded due to compatibility. Both `auto-gptq` and `gptqmodel` failed to build CUDA extensions on Colab's Python 3.12 + CUDA 12.1 environment. The `transformers` native GPTQ loading path also depends on these libraries. AWQ and NF4 together cover the INT4 weight-only quantization regime sufficiently to characterize the Pareto shape.

## Metrics detail

- **Perplexity:** WikiText-2 test set, first 255,488 tokens, non-overlapping 512-token windows, no context sliding.
- **MMLU:** 200-example subset drawn from `cais/mmlu` (all subjects), fixed seed 42, zero-shot with letter-token log-probability comparison.
- **Throughput:** synthetic prompt of `bos_token` x 128, generate 64 tokens, `do_sample=False`, average of 5 timed runs after 1 warmup, at batch 1 and batch 8.
- **Peak VRAM:** measured with `torch.cuda.max_memory_allocated()` after resetting peak stats and running a single forward pass on a 128-token input.

## Reproducibility

Single Colab A100 session. Install pinned dependencies:

    pip install torch==2.4.1 transformers==4.45.2 accelerate==1.0.1 datasets==3.0.1 bitsandbytes==0.44.1 sentencepiece protobuf
    pip install autoawq==0.2.7.post2 --no-build-isolation

See `src/harness.py` for the four measurement functions. See `results/*.json` for raw per-config output. Full `run_sweep.sh` script and pinned `requirements.txt` coming with v0.1.0.

## Directory structure

    quant-pareto/
    - src/harness.py         # measurement functions (perplexity, MMLU, throughput, memory)
    - results/fp16.json      # FP16 baseline
    - results/int8.json      # INT8 dynamic
    - results/awq_int4.json  # AWQ INT4 (Instruct)
    - results/nf4_int4.json  # NF4 INT4 (base)
    - plots/pareto.png       # memory vs quality and throughput vs quality
    - README.md

## Hardware

- NVIDIA A100 (SXM4, 40GB and 80GB variants both used across runs; VRAM measurements from 80GB session, cross-verified on 40GB)
- Colab Pro, PyTorch 2.4.1+cu121


