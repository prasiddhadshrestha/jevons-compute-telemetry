"""Generate 2-panel Option A MATH-500 accuracy & energy figure from committed telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "reports" / "kv_fp8_accuracy_a100" / "kv_fp8_accuracy_summary.json"
OUT_PATH = ROOT / "docs" / "assets" / "kv_fp8_accuracy_a100.png"


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    blocks = summary["blocks"]
    order = ["bf16_kv_bf16", "awq_kv_bf16", "awq_kv_fp8"]
    labels = ["BF16 weights\n+ BF16 KV", "AWQ-Marlin\n+ BF16 KV", "AWQ-Marlin\n+ FP8 KV"]
    colors = ["#1e293b", "#2563eb", "#dc2626"]

    acc_pct = [blocks[k]["accuracy"] * 100.0 for k in order]
    j_corr = [blocks[k]["j_per_correct"] for k in order]
    tok_s = [blocks[k]["tok_per_sec"] for k in order]
    trunc = [blocks[k]["trunc_count"] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    x = np.arange(len(order))

    # Panel A: Paired MATH-500 accuracy (n=500)
    bars1 = ax1.bar(x, acc_pct, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.7)
    ax1.set_ylim(75, 92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("MATH-500 accuracy (%, n=500 paired)", fontsize=9.5, fontweight="bold")
    ax1.set_title(
        "A. Accuracy Unchanged (McNemar p = 1.00)\n"
        "AWQ+FP8 vs AWQ+BF16: 14 wins / 14 losses",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    for bar, k, pct, tr in zip(bars1, order, acc_pct, trunc):
        c = blocks[k]["correct_count"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 0.35,
            f"{pct:.1f}%\n({c}/500, {tr} trunc)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: GPU-board energy per correct answer (J/correct)
    bars2 = ax2.bar(x, j_corr, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.7)
    ax2.set_ylim(0, 1480)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("GPU-board energy per correct answer (J)", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        "B. -43.0% J/correct vs BF16 (-20.9% vs AWQ)\n"
        "Same 500 problems, max_tokens=8192, c=16",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    base_j = j_corr[0]
    for bar, j, ts in zip(bars2, j_corr, tok_s):
        delta = (j / base_j - 1.0) * 100.0
        tag = f"{j:,.0f} J\n({ts:,.0f} tok/s)" if delta == 0 else (
            f"{j:,.0f} J ({delta:+.1f}%)\n{ts:,.0f} tok/s"
        )
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            j + 26,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
