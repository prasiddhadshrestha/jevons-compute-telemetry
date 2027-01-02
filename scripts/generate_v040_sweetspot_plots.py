"""Generate 2-panel v0.4.0 Sweet Spot Pareto figure from committed telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "reports" / "v040_sweetspot_a100" / "sweetspot_summary.json"
OUT_PATH = ROOT / "docs" / "assets" / "v040_sweetspot_a100.png"

ARMS = [
    ("bf16", "BF16 + BF16 KV", "#1e293b", "o"),
    ("awq", "AWQ-Marlin + BF16 KV", "#2563eb", "s"),
    ("awq_kv_fp8", "AWQ-Marlin + FP8 KV", "#dc2626", "^"),
]


def _plot_panel(ax: plt.Axes, data: dict[str, list[dict]], title: str, ylim: tuple[float, float],
                offsets: dict[str, dict[str, tuple[float, float]]]) -> None:
    for key, label, color, marker in ARMS:
        rows = data[key]
        xs = [r["counter_joules"] / 1000.0 for r in rows]
        ys = [r["accuracy"] * 100.0 for r in rows]
        ax.plot(xs, ys, marker=marker, ms=6.2, lw=2.2, color=color, label=label)
        arm_off = offsets.get(key, {})
        for r, x, y in zip(rows, xs, ys):
            if r["budget"] in arm_off:
                dx, dy = arm_off[r["budget"]]
                txt = "uncap" if r["budget"] == "uncapped" else r["budget"]
                ax.annotate(
                    txt,
                    xy=(x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.0,
                    color=color,
                    fontweight="bold",
                    ha="center",
                )
    ax.set_xlabel("Total GPU-board energy for 500 problems (kJ)", fontsize=9.4, fontweight="bold")
    ax.set_ylabel("Accuracy (%, n=500)", fontsize=9.4, fontweight="bold")
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10.1, fontweight="bold", pad=10)
    ax.grid(True, ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    m_offsets = {
        "bf16": {
            "off": (0, 8),
            "512": (18, -4),
            "1024": (0, -13),
            "2048": (0, -12),
            "4096": (0, 8),
            "uncapped": (-8, 8),
        },
        "awq": {
            "off": (-12, 8),
            "512": (4, -14),
            "1024": (20, -2),
            "2048": (16, -2),
            "4096": (0, 8),
            "uncapped": (0, 8),
        },
        "awq_kv_fp8": {
            "off": (-16, -10),
            "512": (-14, -13),
            "1024": (14, -14),
            "2048": (-10, 8),
            "4096": (14, -12),
            "uncapped": (0, 8),
        },
    }
    g_offsets = {
        "bf16": {
            "off": (0, -13),
            "512": (0, 8),
            "1024": (0, 9),
            "2048": (16, -10),
            "4096": (0, 8),
            "uncapped": (-6, 8),
        },
        "awq": {
            "off": (-6, -12),
            "512": (-12, 8),
            "1024": (0, -13),
            "2048": (0, -13),
            "4096": (0, -13),
            "uncapped": (-6, -13),
        },
        "awq_kv_fp8": {
            "off": (-8, 9),
            "512": (12, -12),
            "1024": (-14, 10),
            "2048": (0, 8),
            "4096": (0, 8),
            "uncapped": (-6, 8),
        },
    }

    _plot_panel(
        ax1,
        summary["math500"],
        "A. MATH-500: Capped Thinking Dips Below 'off'\n"
        "bf16 512 vs off: -5.2 pp (p=0.002) at +44% energy",
        (71.5, 98.5),
        m_offsets,
    )
    _plot_panel(
        ax2,
        summary["gsm8k"],
        "B. GSM8K-500: 512 Hits Ceiling at 4x Less Energy\n"
        "bf16 512 vs uncap: +0.0 pp (p=1.00), 62 vs 250 kJ",
        (81.5, 95.5),
        g_offsets,
    )
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout(w_pad=2.4)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
