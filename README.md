# quant-pareto

Reproducible benchmarks characterizing the perplexity–throughput–memory Pareto for modern LLM quantization methods on Llama-3.2-1B.

**Work in progress.** Three of four configs benchmarked. GPTQ INT4 pending.

## Configs benchmarked

| Config | Base model | Method | Library |
|--------|-----------|--------|---------|
| FP16 | Llama-3.2-1B | Baseline | transformers |
| INT8 | Llama-3.2-1B | Dynamic quantization | bitsandbytes |
| AWQ INT4 | Llama-3.2-1B-**Instruct** | Activation-aware weight quantization | AutoAWQ |
| GPTQ INT4 | *(pending)* | Hessian-based quantization | *(pending)* |

Note: the AWQ config uses the Instruct variant because pre-quantized checkpoints for the base model were not available; this is disclosed in the results.

## Metrics

- **Perplexity** on WikiText-2 test (~255K tokens)
- **MMLU accuracy** on a fixed 200-example subset (seed=42)
- **Throughput** in tokens/sec at batch 1 and batch 8
- **Peak VRAM** during forward pass

## Current results (single A100-SXM4-80GB)

| Config | Peak VRAM (GB) | Perplexity | MMLU | tok/s (batch 1) | tok/s (batch 8) |
|--------|---------------:|-----------:|-----:|----------------:|----------------:|
| FP16 | 2.59 | 12.93 | 0.370 | 51.7 | 397.3 |
| INT8 | 1.62 | 13.12 | 0.365 | 12.2 | 97.3 |
| AWQ INT4 (Instruct) | 1.14 | 19.70 | 0.515 | 30.9 | 220.2 |

## Directory structure

- `src/harness.py` — evaluation functions (perplexity, MMLU, throughput, memory)
- `results/*.json` — raw measurement dumps per config
- `plots/` — (pending)

## Reproducibility

Run in a Colab notebook with A100 GPU:
1. Install pinned dependencies (see `requirements.txt` — pending)
2. Download models to a persistent cache
3. Import functions from `src/harness.py`
4. Run per-config load and evaluation

Full `run_sweep.sh` script coming with v0.1.0.
