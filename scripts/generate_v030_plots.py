"""Generate CLAIMS.md-compliant v0.3.0 figures from reports/v030_ablation/."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jct import decompose_v03_ablation, load_v03_ablation_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports" / "v030_ablation" / "jct_v030_ablation_manifest.json"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def _cell_map(summary: dict) -> dict[tuple[str, str, int], dict]:
    return {
        (c["engine"], c["precision_config"], int(c["concurrency"])): c for c in summary["cells"]
    }


def plot_awq_marlin_vs_bf16(summary: dict) -> Path:
    cmap = _cell_map(summary)
    concs = [1, 4, 16]
    x = np.arange(len(concs))
    w = 0.34

    bf_gross = [float(cmap[("vllm", "bf16", c)]["mean_e_success_gross"]) for c in concs]
    awq_gross = [float(cmap[("vllm", "awq_marlin", c)]["mean_e_success_gross"]) for c in concs]
    bf_inc = [float(cmap[("vllm", "bf16", c)]["mean_e_success_inc"]) for c in concs]
    awq_inc = [float(cmap[("vllm", "awq_marlin", c)]["mean_e_success_inc"]) for c in concs]

    bf_tps = [float(cmap[("vllm", "bf16", c)]["mean_tokens_per_sec"]) for c in concs]
    awq_tps = [float(cmap[("vllm", "awq_marlin", c)]["mean_tokens_per_sec"]) for c in concs]

    bf_err = [
        [
            bf_gross[i] - float(cmap[("vllm", "bf16", c)]["e_success_gross_range"][0])
            for i, c in enumerate(concs)
        ],
        [
            float(cmap[("vllm", "bf16", c)]["e_success_gross_range"][1]) - bf_gross[i]
            for i, c in enumerate(concs)
        ],
    ]
    awq_err = [
        [
            awq_gross[i] - float(cmap[("vllm", "awq_marlin", c)]["e_success_gross_range"][0])
            for i, c in enumerate(concs)
        ],
        [
            float(cmap[("vllm", "awq_marlin", c)]["e_success_gross_range"][1]) - awq_gross[i]
            for i, c in enumerate(concs)
        ],
    ]

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9}
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: GPU-board energy (NVML) per correct answer
    b1 = ax1.bar(
        x - w / 2,
        bf_gross,
        width=w,
        color="#1d4ed8",
        edgecolor="#0f172a",
        linewidth=0.7,
        yerr=bf_err,
        capsize=4,
        label="vLLM BF16 Gross (35-36/40)",
    )
    b2 = ax1.bar(
        x + w / 2,
        awq_gross,
        width=w,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.7,
        yerr=awq_err,
        capsize=4,
        label="vLLM AWQ-Marlin Gross (33/40)",
    )
    ax1.plot(
        x - w / 2,
        bf_inc,
        marker="o",
        ls="--",
        lw=1.4,
        color="#93c5fd",
        label="BF16 Above-Idle (~18 W idle)",
    )
    ax1.plot(
        x + w / 2,
        awq_inc,
        marker="s",
        ls="--",
        lw=1.4,
        color="#5eead4",
        label="AWQ-Marlin Above-Idle",
    )

    for i, (bar_b, bar_a) in enumerate(zip(b1, b2, strict=True)):
        cut_pct = (1.0 - awq_gross[i] / bf_gross[i]) * 100.0
        ax1.text(
            bar_b.get_x() + bar_b.get_width() / 2,
            bf_gross[i] + 16,
            f"{bf_gross[i]:.1f} J",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1e3a8a",
        )
        ax1.text(
            bar_a.get_x() + bar_a.get_width() / 2,
            awq_gross[i] + 16,
            f"{awq_gross[i]:.1f} J\n(-{cut_pct:.1f}%)",
            ha="center",
            fontsize=8.1,
            fontweight="bold",
            color="#115e59",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"c={c}\n(offline)" for c in concs])
    ax1.set_ylim(0, 860)
    ax1.set_ylabel(
        "GPU-Board Energy (NVML) per Correct Answer (J)", fontsize=9.5, fontweight="bold"
    )
    ax1.set_title(
        "A. AWQ-Marlin vs. BF16 in vLLM 0.35.0 (NVIDIA L4)\n"
        "58.8%-62.9% less GPU-board J/correct (range over 3 repeats)",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Speed at 72 W Board Limit
    p1 = ax2.bar(
        x - w / 2,
        bf_tps,
        width=w,
        color="#1d4ed8",
        edgecolor="#0f172a",
        linewidth=0.7,
        label="vLLM BF16 (~71.9 W)",
    )
    p2 = ax2.bar(
        x + w / 2,
        awq_tps,
        width=w,
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.7,
        label="vLLM AWQ-Marlin (~71.9 W)",
    )

    for i, (bar_b, bar_a) in enumerate(zip(p1, p2, strict=True)):
        spd = awq_tps[i] / bf_tps[i]
        ax2.text(
            bar_b.get_x() + bar_b.get_width() / 2,
            bf_tps[i] + 16,
            f"{bf_tps[i]:.1f}",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1e3a8a",
        )
        ax2.text(
            bar_a.get_x() + bar_a.get_width() / 2,
            awq_tps[i] + 16,
            f"{awq_tps[i]:.1f}\n({spd:.2f}x)",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#115e59",
        )

    ax2.annotate(
        "Both configs sat at the L4's\n72 W board limit (71.7-72.0 W):\n"
        "energy fell because runtime fell",
        xy=(1.5, 420),
        xytext=(0.1, 610),
        fontsize=8.3,
        fontweight="bold",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"c={c}\n(offline)" for c in concs])
    ax2.set_ylim(0, 960)
    ax2.set_ylabel("Decode Throughput (tokens / sec)", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        "B. Mechanism: Same 72 W Power, 2.6-2.9x Less Wall Time\n"
        "Accuracy: 33/40 AWQ vs. 35-36/40 BF16 (unresolved at n=40)",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    out = ASSETS / "v030_awq_marlin_vs_bf16.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_engine_and_stack_ladder(summary: dict) -> Path:
    cmap = _cell_map(summary)

    # Panel A: Block 2 BF16 Engine vs Scheduling (HF static vs vLLM at 1 and 16)
    hf1 = float(cmap[("hf_static", "bf16", 1)]["mean_e_success_gross"])
    vl1 = float(cmap[("vllm", "bf16", 1)]["mean_e_success_gross"])
    hf16 = float(cmap[("hf_static", "bf16", 16)]["mean_e_success_gross"])
    vl16 = float(cmap[("vllm", "bf16", 16)]["mean_e_success_gross"])
    awq16 = float(cmap[("vllm", "awq_marlin", 16)]["mean_e_success_gross"])
    hf_pad = float(cmap[("hf_static", "bf16", 16)]["mean_padding_waste_ratio"]) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    x1 = np.arange(2)
    w = 0.34
    hb = ax1.bar(
        x1 - w / 2,
        [hf1, hf16],
        width=w,
        color="#64748b",
        edgecolor="#0f172a",
        linewidth=0.7,
        label="HF static BF16",
    )
    vb = ax1.bar(
        x1 + w / 2,
        [vl1, vl16],
        width=w,
        color="#1d4ed8",
        edgecolor="#0f172a",
        linewidth=0.7,
        label="vLLM 0.35.0 BF16",
    )

    cuts = [(1.0 - vl1 / hf1) * 100.0, (1.0 - vl16 / hf16) * 100.0]
    for i, (b_h, b_v) in enumerate(zip(hb, vb, strict=True)):
        hv = b_h.get_height()
        vv = b_v.get_height()
        ax1.text(
            b_h.get_x() + b_h.get_width() / 2,
            hv + 24,
            f"{hv:.1f} J",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#334155",
        )
        ax1.text(
            b_v.get_x() + b_v.get_width() / 2,
            vv + 24,
            f"{vv:.1f} J\n(-{cuts[i]:.1f}%)",
            ha="center",
            fontsize=8.4,
            fontweight="bold",
            color="#1e3a8a",
        )

    ax1.annotate(
        f"HF B=16 measured\npadding waste: {hf_pad:.1f}%\n(16+16+8 static chunks)",
        xy=(1 - w / 2, hf16 + 75),
        xytext=(0.55, 520),
        fontsize=8.2,
        fontweight="bold",
        color="#334155",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f1f5f9", "edgecolor": "#94a3b8"},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.1},
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(["B = c = 1\n(engine stack effect)", "B = c = 16\n(engine + scheduling)"])
    ax1.set_ylim(0, 1320)
    ax1.set_ylabel(
        "GPU-Board Energy (NVML) per Correct Answer (J)", fontsize=9.5, fontweight="bold"
    )
    ax1.set_title(
        "A. Block 2: HF Static vs. vLLM (BF16 Only, n=40)\n"
        "-35.1% at 1 prompt; -53.7% at 16 concurrent prompts",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Full v0.3.0 Stack Ladder (within v0.3.0 only)
    labels = [
        "HF static\nBF16 B=1",
        "vLLM\nBF16 c=1",
        "HF static\nBF16 B=16",
        "vLLM\nBF16 c=16",
        "vLLM\nAWQ c=16",
    ]
    vals = [hf1, vl1, hf16, vl16, awq16]
    colors = ["#94a3b8", "#60a5fa", "#475569", "#1d4ed8", "#0f766e"]
    x2 = np.arange(len(labels))
    bars = ax2.bar(x2, vals, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.7)

    for bar, v in zip(bars, vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 24,
            f"{v:.1f} J",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )

    tot_cut = (1.0 - awq16 / hf1) * 100.0
    factor = hf1 / awq16
    ax2.annotate(
        f"Full v0.3.0 stack:\n-{tot_cut:.1f}% ({factor:.1f}x less)\nGPU-board J/correct",
        xy=(4, awq16 + 75),
        xytext=(2.15, 760),
        fontsize=8.5,
        fontweight="bold",
        color="#115e59",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdfa", "edgecolor": "#5eead4"},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.2},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylim(0, 1320)
    ax2.set_ylabel(
        "GPU-Board Energy (NVML) per Correct Answer (J)", fontsize=9.5, fontweight="bold"
    )
    ax2.set_title(
        "B. Within-v0.3.0 Gross GPU-Board Energy Ladder (L4)\n"
        "Steady-state generation only; 3 repeats (range <2%)",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    out = ASSETS / "v030_engine_scheduling_decomposition.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    records = load_v03_ablation_manifest(MANIFEST)
    summary = decompose_v03_ablation(records)
    p1 = plot_awq_marlin_vs_bf16(summary)
    p2 = plot_engine_and_stack_ladder(summary)
    print(f"Generated:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
