"""Generate the two Pareto plots from results/*.json.

Usage:
    python -m scripts.make_plots
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


CONFIGS = ["fp16", "int8", "awq_int4", "nf4_int4"]
LABELS = {
    "fp16": "FP16 (base)",
    "int8": "INT8 (base)",
    "awq_int4": "AWQ INT4 (Instruct)",
    "nf4_int4": "NF4 INT4 (base)",
}
COLORS = {
    "fp16": "#1f77b4",
    "int8": "#ff7f0e",
    "awq_int4": "#2ca02c",
    "nf4_int4": "#d62728",
}


def main():
    root = Path(__file__).parent.parent
    results_dir = root / "results"
    plots_dir = root / "plots"
    plots_dir.mkdir(exist_ok=True)

    data = {}
    for cfg in CONFIGS:
        with open(results_dir / f"{cfg}.json") as f:
            data[cfg] = json.load(f)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

    for cfg in CONFIGS:
        ax[0].scatter(
            data[cfg]["peak_vram_gb"], data[cfg]["perplexity"],
            s=180, color=COLORS[cfg], label=LABELS[cfg],
            edgecolor="black", linewidth=0.5, zorder=3,
        )
    ax[0].set_xlabel("Peak VRAM (GB)", fontsize=11)
    ax[0].set_ylabel("Perplexity - WikiText-2 (lower = better)", fontsize=11)
    ax[0].set_title("Memory vs Quality Pareto", fontsize=12)
    ax[0].grid(alpha=0.3, zorder=1)
    ax[0].legend(loc="best", fontsize=9)

    for cfg in CONFIGS:
        ax[1].scatter(
            data[cfg]["tokens_per_sec_batch1"], data[cfg]["perplexity"],
            s=180, color=COLORS[cfg], label=LABELS[cfg],
            edgecolor="black", linewidth=0.5, zorder=3,
        )
    ax[1].set_xlabel("Throughput (tokens/sec, batch 1)", fontsize=11)
    ax[1].set_ylabel("Perplexity - WikiText-2 (lower = better)", fontsize=11)
    ax[1].set_title("Throughput vs Quality Pareto", fontsize=12)
    ax[1].grid(alpha=0.3, zorder=1)
    ax[1].legend(loc="best", fontsize=9)

    plt.suptitle("Llama-3.2-1B Quantization Pareto (single A100)", fontsize=13, y=1.02)
    plt.tight_layout()

    out_path = plots_dir / "pareto.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
