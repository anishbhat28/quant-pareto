"""Load a specific quantization config and run the full harness.

Usage:
    python -m scripts.run_config {fp16|int8|awq_int4|nf4_int4}

Writes results/{config}.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import torch
from pathlib import Path

# Add src to path so we can import the harness
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from harness import (
    measure_perplexity,
    measure_mmlu,
    measure_throughput,
    measure_memory,
)


def load_fp16():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="cuda"
    )
    model.eval()
    return model, tokenizer, {"model": model_id, "base_model": model_id}


def load_int8():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    model_id = "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="cuda"
    )
    model.eval()
    return model, tokenizer, {"model": model_id, "base_model": model_id}


def load_awq_int4():
    from transformers import AutoTokenizer
    from awq import AutoAWQForCausalLM
    model_id = "ciCic/llama-3.2-1B-Instruct-AWQ"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    awq_model = AutoAWQForCausalLM.from_quantized(
        model_id, device_map="auto", fuse_layers=False,
    )
    return awq_model.model, tokenizer, {
        "model": model_id,
        "base_model": "meta-llama/Llama-3.2-1B-Instruct",
        "note": "Instruct variant; base-model AWQ checkpoint not available",
    }


def load_nf4_int4():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    model_id = "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto",
    )
    model.eval()
    return model, tokenizer, {"model": model_id, "base_model": model_id}


LOADERS = {
    "fp16": load_fp16,
    "int8": load_int8,
    "awq_int4": load_awq_int4,
    "nf4_int4": load_nf4_int4,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=list(LOADERS.keys()))
    args = parser.parse_args()

    print(f"=== Loading {args.config} ===")
    model, tokenizer, extra_metadata = LOADERS[args.config]()

    mem = measure_memory(model)
    print(f"Memory: {mem}")

    print("Running perplexity...")
    ppl = measure_perplexity(model, tokenizer)
    print(f"Perplexity: {ppl}")

    print("Running MMLU...")
    mmlu = measure_mmlu(model, tokenizer)
    print(f"MMLU: {mmlu}")

    print("Running throughput...")
    tput = measure_throughput(model, tokenizer)
    print(f"Throughput: {tput}")

    results = {
        "config": args.config,
        "gpu": torch.cuda.get_device_name(0),
        **extra_metadata,
        **mem,
        **ppl,
        **mmlu,
        **tput,
    }

    out_path = Path(__file__).parent.parent / "results" / f"{args.config}.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {out_path}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
