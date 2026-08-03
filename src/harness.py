"""Evaluation harness for LLM quantization benchmarking.

Provides four measurement functions used across all configs:
- measure_perplexity: WikiText-2 sample
- measure_mmlu: 200-example MMLU subset
- measure_throughput: tokens/sec at batch 1 and 8
- measure_memory: peak VRAM and model size
"""
from __future__ import annotations

import time
import torch
import numpy as np
from datasets import load_dataset


# Reproducibility
SEED = 42

# Measurement constants
PERPLEXITY_MAX_SAMPLES = 500
PERPLEXITY_SEQ_LEN = 512
MMLU_MAX_EXAMPLES = 200
THROUGHPUT_PROMPT_LEN = 128
THROUGHPUT_GEN_LEN = 64
THROUGHPUT_N_RUNS = 5
THROUGHPUT_BATCH_SIZES = [1, 8]


def measure_perplexity(model, tokenizer, max_samples=PERPLEXITY_MAX_SAMPLES,
                       seq_len=PERPLEXITY_SEQ_LEN, device="cuda"):
    """Perplexity on WikiText-2 test set, non-overlapping sliding window."""
    model.eval()
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids

    total_tokens = input_ids.shape[1]
    max_tokens = min(max_samples * seq_len, total_tokens)

    nll_sum = 0.0
    n_tokens = 0
    with torch.no_grad():
        for i in range(0, max_tokens - seq_len, seq_len):
            batch = input_ids[:, i:i + seq_len].to(device)
            outputs = model(batch, labels=batch)
            nll_sum += outputs.loss.item() * seq_len
            n_tokens += seq_len

    avg_nll = nll_sum / n_tokens
    ppl = float(np.exp(avg_nll))
    return {"perplexity": ppl, "n_tokens_evaluated": n_tokens}


def measure_mmlu(model, tokenizer, max_examples=MMLU_MAX_EXAMPLES, device="cuda"):
    """Zero-shot MMLU accuracy on a fixed 200-example subset."""
    model.eval()
    dataset = load_dataset("cais/mmlu", "all", split="test")
    indices = np.random.RandomState(SEED).permutation(len(dataset))[:max_examples]

    letters = ["A", "B", "C", "D"]
    letter_ids = [tokenizer.encode(f" {L}", add_special_tokens=False)[-1]
                  for L in letters]

    n_correct = 0
    with torch.no_grad():
        for idx in indices:
            example = dataset[int(idx)]
            prompt = f"Question: {example['question']}\n"
            for L, C in zip(letters, example["choices"]):
                prompt += f"{L}. {C}\n"
            prompt += "Answer:"
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            logits = model(input_ids).logits[0, -1]
            pred_idx = logits[letter_ids].argmax().item()
            if pred_idx == example["answer"]:
                n_correct += 1

    return {"mmlu_accuracy": n_correct / max_examples, "n_examples": max_examples}


def measure_throughput(model, tokenizer,
                       prompt_len=THROUGHPUT_PROMPT_LEN,
                       gen_len=THROUGHPUT_GEN_LEN,
                       n_runs=THROUGHPUT_N_RUNS,
                       batch_sizes=THROUGHPUT_BATCH_SIZES,
                       device="cuda"):
    """Generation throughput in tokens/sec at each batch size."""
    model.eval()
    results = {}
    for bsz in batch_sizes:
        prompt_ids = torch.full((bsz, prompt_len), tokenizer.bos_token_id or 1,
                                dtype=torch.long, device=device)
        # Warmup
        with torch.no_grad():
            _ = model.generate(prompt_ids, max_new_tokens=gen_len,
                             do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
        # Timed runs
        times = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                _ = model.generate(prompt_ids, max_new_tokens=gen_len,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        mean_time = float(np.mean(times))
        results[f"tokens_per_sec_batch{bsz}"] = (bsz * gen_len) / mean_time
        results[f"latency_sec_batch{bsz}"] = mean_time
        results[f"latency_std_sec_batch{bsz}"] = float(np.std(times))
    return results


def measure_memory(model):
    """Peak VRAM during forward pass and total parameter size."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dummy_input = torch.tensor([[1] * 128], device="cuda")
    with torch.no_grad():
        _ = model(dummy_input)
    peak_bytes = torch.cuda.max_memory_allocated()
    return {
        "peak_vram_gb": peak_bytes / 1e9,
        "model_size_gb": sum(p.numel() * p.element_size()
                             for p in model.parameters()) / 1e9,
    }
