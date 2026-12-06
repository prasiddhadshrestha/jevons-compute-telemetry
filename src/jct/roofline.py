"""First-principles memory-bandwidth roofline estimator for LLM token decode."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware memory-bandwidth tier."""

    name: str
    bandwidth_gb_s: float
    note: str


HARDWARE_TIERS: tuple[HardwareProfile, ...] = (
    HardwareProfile("Socketed DDR5 (Modular PC/Edge)", 90.0, "Walk down the hallway"),
    HardwareProfile("Apple M3 Air Unified", 100.0, "Fanless laptop unified pool"),
    HardwareProfile("NVIDIA L4 (24 GB GDDR6)", 300.0, "Colab L4 cloud tier"),
    HardwareProfile("NVIDIA RTX 4090 (24 GB GDDR6X)", 1008.0, "Consumer flagship"),
    HardwareProfile("NVIDIA A100 SXM (80 GB HBM2e)", 2039.0, "Data-center HBM"),
    HardwareProfile("NVIDIA H100 SXM (80 GB HBM3)", 3350.0, "Frontier HBM"),
)


def estimate_decode_roofline_tps(
    params_billions: float,
    bits_per_weight: float,
    bandwidth_gb_s: float,
    *,
    efficiency: float = 0.70,
) -> float:
    """Upper-bound batch=1 decode tokens/sec assuming memory-bandwidth bound weights."""
    if params_billions <= 0 or bits_per_weight <= 0 or bandwidth_gb_s <= 0:
        raise ValueError("All roofline inputs must be positive.")
    weight_bytes_gb = params_billions * (bits_per_weight / 8.0)
    effective_bw = bandwidth_gb_s * efficiency
    return round(effective_bw / weight_bytes_gb, 2)


def compare_27b_tiers(bits_per_weight: float = 4.0) -> list[dict[str, float | str]]:
    """Compare theoretical batch=1 decode ceiling for a 27B 4-bit model across tiers."""
    return [
        {
            "hardware": tier.name,
            "bandwidth_gb_s": tier.bandwidth_gb_s,
            "est_tokens_per_sec": estimate_decode_roofline_tps(
                27.0, bits_per_weight, tier.bandwidth_gb_s
            ),
            "note": tier.note,
        }
        for tier in HARDWARE_TIERS
    ]
