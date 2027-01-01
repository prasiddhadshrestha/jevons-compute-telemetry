"""Generate docs/assets/kv_crossover_a100.png from kv_crossover_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "reports" / "kv_crossover_a100" / "kv_crossover_summary.json"
OUT_PATH = ROOT / "docs" / "assets" / "kv_crossover_a100.png"


def main() -> None:
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    bands = s["bands"]
    labels = [b["label"].replace("->", "\n→ ") for b in bands]
    x = np.arange(len(bands))

    bf_m = [b["arms"]["bf16_kv_bf16"]["mean_j_per_tok"] for b in bands]
    aw_m = [b["arms"]["awq_kv_bf16"]["mean_j_per_tok"] for b in bands]
    fp_m = [b["arms"]["awq_kv_fp8"]["mean_j_per_tok"] for b in bands]

    bf_err = [
        [m - b["arms"]["bf16_kv_bf16"]["min_j_per_tok"] for m, b in zip(bf_m, bands, strict=True)],
        [b["arms"]["bf16_kv_bf16"]["max_j_per_tok"] - m for m, b in zip(bf_m, bands, strict=True)],
    ]
    aw_err = [
        [m - b["arms"]["awq_kv_bf16"]["min_j_per_tok"] for m, b in zip(aw_m, bands, strict=True)],
        [b["arms"]["awq_kv_bf16"]["max_j_per_tok"] - m for m, b in zip(aw_m, bands, strict=True)],
    ]
    fp_err = [
        [m - b["arms"]["awq_kv_fp8"]["min_j_per_tok"] for m, b in zip(fp_m, bands, strict=True)],
        [b["arms"]["awq_kv_fp8"]["max_j_per_tok"] - m for m, b in zip(fp_m, bands, strict=True)],
    ]

    bonus = s["bonus_awq_kv_fp8_16384"]
    r_aw = [b["ratio_awq_over_bf16"] for b in bands]
    p_aw = [b["pred_awq_over_bf16"] for b in bands]
    r_fp = [b["ratio_awq_fp8_over_bf16"] for b in bands]
    p_fp = [b["pred_awq_fp8_over_bf16"] for b in bands]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Marginal J/token vs context band
    ax1.errorbar(
        x,
        bf_m,
        yerr=bf_err,
        marker="o",
        lw=2.3,
        capsize=3.5,
        color="#1e293b",
        label="BF16 weights + BF16 KV",
    )
    ax1.errorbar(
        x,
        aw_m,
        yerr=aw_err,
        marker="s",
        lw=2.3,
        capsize=3.5,
        color="#2563eb",
        label="AWQ-Marlin + BF16 KV",
    )
    ax1.errorbar(
        x,
        fp_m,
        yerr=fp_err,
        marker="^",
        lw=2.3,
        capsize=3.5,
        color="#dc2626",
        label="AWQ-Marlin + FP8 KV",
    )
    # Bonus 8k->16k FP8 KV point
    ax1.scatter(
        [len(bands)],
        [bonus["mean_j_per_tok"]],
        marker="^",
        s=75,
        color="#dc2626",
        edgecolors="#0f172a",
        linewidths=0.9,
        zorder=5,
        label="AWQ+FP8 8k→16k (n=1; BF16 OOMs)",
    )
    ax1.plot(
        [len(bands) - 1, len(bands)],
        [fp_m[-1], bonus["mean_j_per_tok"]],
        ls="--",
        lw=1.4,
        color="#dc2626",
    )
    ax1.axhline(bf_m[-1], color="#94a3b8", ls=":", lw=1.2)
    ax1.annotate(
        "Same J/tok at 2× length\n(0.371 vs 0.372 J/tok)",
        xy=(len(bands), bonus["mean_j_per_tok"]),
        xytext=(3.2, 0.415),
        fontsize=8.0,
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    )
    ax1.set_xticks(list(range(len(bands) + 1)))
    ax1.set_xticklabels(labels + ["8192\n→ 16384"], fontsize=8.3)
    ax1.set_ylim(0.03, 0.47)
    ax1.set_ylabel("Marginal GPU-board energy (J / token)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "A. KV-Cache Energy Tax (A100-SXM4-40GB, c=16)\n"
        "BF16 2.38× from 512→1k to 4k→8k; [min, max] n=3",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="upper left", fontsize=7.9, frameon=True)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Measured vs naive bandwidth-model ratio
    ax2.plot(x, r_aw, marker="s", lw=2.3, color="#2563eb", label="Measured AWQ / BF16")
    ax2.plot(x, p_aw, ls="--", lw=1.5, color="#60a5fa", label="Model AWQ / BF16 (W/c + L·k)")
    ax2.plot(x, r_fp, marker="^", lw=2.3, color="#dc2626", label="Measured AWQ+FP8 / BF16")
    ax2.plot(x, p_fp, ls="--", lw=1.5, color="#f87171", label="Model AWQ+FP8 / BF16")
    ax2.axhline(1.0, color="#64748b", ls=":", lw=1.1)

    for i in range(len(bands)):
        ax2.text(
            x[i],
            r_aw[i] + 0.024,
            f"{r_aw[i]:.3f}",
            ha="center",
            fontsize=8.0,
            color="#1d4ed8",
            fontweight="bold",
        )
        ax2.text(
            x[i],
            r_fp[i] - 0.042,
            f"{r_fp[i]:.3f}",
            ha="center",
            fontsize=8.0,
            color="#b91c1c",
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylim(0.28, 1.05)
    ax2.set_ylabel(
        "Energy-per-token ratio vs. BF16 (lower = bigger win)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.set_title(
        "B. AWQ Lead Shrinks With Length; FP8 KV Flattens It\n"
        "AWQ: 0.60→0.84; AWQ+FP8: flat 0.54–0.60 (-40% at 4k→8k)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="lower right", fontsize=7.9, frameon=True)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
