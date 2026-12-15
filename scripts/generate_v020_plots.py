"""Generate v0.2.0 README figures from reports/v020_batch_sweep/batch_sweep_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "reports" / "v020_batch_sweep" / "batch_sweep_summary.json"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def plot_batch_crossover(summary: dict) -> Path:
    comps = summary["comparisons"]
    batches = [int(c["batch_size"]) for c in comps]
    x = np.arange(len(batches))

    bf_gross = [float(c["baseline"]["e_success_gross"]) for c in comps]
    nf_gross = [float(c["optimized"]["e_success_gross"]) for c in comps]
    bf_inc = [float(c["baseline"]["e_success_inc"]) for c in comps]
    nf_inc = [float(c["optimized"]["e_success_inc"]) for c in comps]

    bf_tps = [float(c["baseline"]["tokens_per_sec"]) for c in comps]
    nf_tps = [float(c["optimized"]["tokens_per_sec"]) for c in comps]
    nf_waste = [float(c["optimized"]["padding_waste_ratio"]) * 100.0 for c in comps]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: E_success (Gross & Incremental)
    ax1.plot(
        x,
        bf_gross,
        marker="o",
        lw=2.3,
        color="#1d4ed8",
        label="BF16 Gross GPU (Idle-Inclusive)",
    )
    ax1.plot(
        x,
        nf_gross,
        marker="s",
        lw=2.3,
        color="#dc2626",
        label="NF4 4-bit Gross GPU (Idle-Inclusive)",
    )
    ax1.plot(
        x,
        bf_inc,
        marker="o",
        lw=1.5,
        ls="--",
        color="#60a5fa",
        alpha=0.9,
        label="BF16 Incremental (Above Idle)",
    )
    ax1.plot(
        x,
        nf_inc,
        marker="s",
        lw=1.5,
        ls="--",
        color="#f87171",
        alpha=0.9,
        label="NF4 4-bit Incremental (Above Idle)",
    )

    for xi, bg, ng in zip(x, bf_gross, nf_gross, strict=True):
        offset_b = 35 if bg >= ng else -55
        offset_n = 35 if ng > bg else -55
        ax1.text(
            xi,
            bg + offset_b,
            f"{bg:.0f} J",
            ha="center",
            fontsize=8.3,
            color="#1e3a8a",
            fontweight="bold",
        )
        ax1.text(
            xi,
            ng + offset_n,
            f"{ng:.0f} J",
            ha="center",
            fontsize=8.3,
            color="#991b1b",
            fontweight="bold",
        )

    ax1.annotate(
        "BF16 B=1->16:\n-89.5% gross J/correct\n(9.5x less GPU energy)",
        xy=(4, bf_gross[-1]),
        xytext=(2.35, 920),
        fontsize=8.3,
        fontweight="bold",
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.1},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"B={b}" + ("\n(n=32)" if b == 16 else "\n(n=40)") for b in batches])
    ax1.set_ylim(0, 1460)
    ax1.set_ylabel("Energy per Correct Answer, E_success (Joules)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "A. Energy per Correct Answer (NVIDIA L4, Qwen3-4B)\n"
        "Batching BF16 beats 4-bit NF4 at every B >= 2 in this sweep",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Throughput (tok/s) + Straggler Waste
    ax2.plot(x, bf_tps, marker="o", lw=2.4, color="#1d4ed8", label="BF16 Measured (tok/s)")
    ax2.plot(x, nf_tps, marker="s", lw=2.4, color="#dc2626", label="NF4 4-bit Measured (tok/s)")
    ax2.fill_between(
        x, nf_tps, bf_tps, color="#fee2e2", alpha=0.35, label="NF4 Dequant + Straggler Gap"
    )

    for xi, bt, nt in zip(x, bf_tps, nf_tps, strict=True):
        ax2.text(
            xi, bt + 4.5, f"{bt:.1f}", ha="center", fontsize=8.5, color="#1e3a8a", fontweight="bold"
        )
        ax2.text(
            xi, nt - 9.5, f"{nt:.1f}", ha="center", fontsize=8.5, color="#991b1b", fontweight="bold"
        )

    ax2.annotate(
        f"No NF4 Crossover:\n0.53x speed at B=16\n(Pad waste: {nf_waste[-1]:.1f}%)",
        xy=(4, nf_tps[-1]),
        xytext=(1.75, 118),
        fontsize=8.3,
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"B={b}" + ("\n(n=32)" if b == 16 else "\n(n=40)") for b in batches])
    ax2.set_ylim(0, 172)
    ax2.set_ylabel("Aggregate Decode Throughput (tokens / sec)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "B. Throughput Scaling vs. Dequantization Bottleneck\n"
        "NF4 never overtakes BF16 across B = 1..16",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    out = ASSETS / "batch_crossover_energy_throughput.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_jevons_rebound_surface(summary: dict) -> Path:
    comps = summary["comparisons"]
    batches = [int(c["batch_size"]) for c in comps]
    x = np.arange(len(batches))

    m_inc = [float(c["m_star_incremental"]) for c in comps]
    m_gross = [float(c["m_star_gross"]) for c in comps]
    gaps = [float(c["wall_plug_gap_pp"]) for c in comps]
    nf_waste = [float(c["optimized"]["padding_waste_ratio"]) * 100.0 for c in comps]
    bf_waste = [float(c["baseline"]["padding_waste_ratio"]) * 100.0 for c in comps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Jevons Break-Even Multiplier m* across Batch Sizes
    ax1.axhspan(1.0, 2.35, color="#dcfce7", alpha=0.45, label="NF4 Saves Energy Until m* Demand")
    ax1.axhspan(
        0.0, 1.0, color="#fee2e2", alpha=0.45, label="m* < 1.0: NF4 Already Hungrier Than BF16"
    )
    ax1.axhline(1.0, color="#b91c1c", linestyle="--", linewidth=1.4)

    ax1.plot(x, m_inc, marker="o", lw=2.3, color="#0f766e", label="m* Incremental (Compute Only)")
    ax1.plot(x, m_gross, marker="s", lw=2.3, color="#dc2626", label="m* Gross GPU (Idle-Inclusive)")

    for xi, mi, mg in zip(x, m_inc, m_gross, strict=True):
        ax1.text(
            xi,
            mi + 0.06,
            f"{mi + 1e-9:.2f}x",
            ha="center",
            fontsize=8.5,
            color="#115e59",
            fontweight="bold",
        )
        y_g = mg - 0.12 if abs(mi - mg) > 0.15 else mg - 0.14
        ax1.text(
            xi,
            y_g,
            f"{mg + 1e-9:.2f}x",
            ha="center",
            fontsize=8.5,
            color="#991b1b",
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"B={b}" for b in batches])
    ax1.set_ylim(0.25, 2.35)
    ax1.set_ylabel("Break-Even Demand Multiplier, m* = 1 / r_e", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "A. Jevons Break-Even Headroom (m*) Across Batch Sizes\n"
        "Gross GPU savings vanish at B >= 2 in this sweep",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Idle Gap Shrinkage vs Static-Batching Straggler Waste
    width = 0.28
    b1 = ax2.bar(
        x - width,
        gaps,
        width=width,
        color="#2563eb",
        edgecolor="#0f172a",
        linewidth=0.7,
        label="Idle Gap (r_e_gross - r_e_inc, pp)",
    )
    b2 = ax2.bar(
        x,
        bf_waste,
        width=width,
        color="#64748b",
        edgecolor="#0f172a",
        linewidth=0.7,
        label="BF16 Padding Waste (%)",
    )
    b3 = ax2.bar(
        x + width,
        nf_waste,
        width=width,
        color="#f97316",
        edgecolor="#0f172a",
        linewidth=0.7,
        label="NF4 Padding Waste (%)",
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.0,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#0f172a",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"B={b}" for b in batches])
    ax2.set_ylim(0, 66)
    ax2.set_ylabel("Percentage Points / Waste (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "B. Why Batching Flips the Trade-Off\n"
        "Idle-power gap shrinks (-24 pp) while straggler waste climbs",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="upper center", fontsize=7.9, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    out = ASSETS / "jevons_rebound_surface.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    p1 = plot_batch_crossover(summary)
    p2 = plot_jevons_rebound_surface(summary)
    print(f"Generated:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
