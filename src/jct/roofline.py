"""First-principles memory-bandwidth & compute roofline estimator for LLM token decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RooflineRegime = Literal["memory_bound", "compute_bound"]


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware memory-bandwidth and dense BF16/FP16 compute tier."""

    name: str
    bandwidth_gb_s: float
    note: str
    peak_tflops_bf16: float = 0.0


@dataclass(frozen=True)
class RooflinePoint:
    """Two-regime decode roofline prediction at a specific batch size."""

    batch_size: int
    bits_per_weight: float
    operational_intensity_flops_per_byte: float
    ridge_point_flops_per_byte: float
    regime: RooflineRegime
    aggregate_tokens_per_sec: float
    per_sequence_tokens_per_sec: float
    weight_bytes_gb: float
    kv_bytes_gb: float
    theoretical_ridge_batch: float


# Dense (non-sparse) BF16/FP16 Tensor Core / accelerator peaks from vendor datasheets.
HARDWARE_TIERS: tuple[HardwareProfile, ...] = (
    HardwareProfile("Socketed DDR5 (Modular PC/Edge)", 90.0, "Walk down the hallway", 2.0),
    HardwareProfile("Apple M3 Air Unified", 100.0, "Fanless laptop unified pool", 7.1),
    # WHY: Dense BF16/FP16 datasheet peaks; isolates NF4 unpacking and padding overhead.
    HardwareProfile("NVIDIA L4 (24 GB GDDR6)", 300.0, "Colab L4 cloud tier", 121.0),
    HardwareProfile("NVIDIA RTX 4090 (24 GB GDDR6X)", 1008.0, "Consumer flagship", 165.2),
    HardwareProfile("NVIDIA A100 SXM (80 GB HBM2e)", 2039.0, "Data-center HBM", 312.0),
    HardwareProfile("NVIDIA H100 SXM (80 GB HBM3)", 3350.0, "Frontier HBM", 989.0),
)


def estimate_decode_roofline_tps(
    params_billions: float,
    bits_per_weight: float,
    bandwidth_gb_s: float,
    *,
    # WHY: 0.70 captures realistic sustained HBM/GDDR6 utilization vs raw datasheet burst bandwidth.
    efficiency: float = 0.70,
) -> float:
    """Upper-bound batch=1 decode tokens/sec assuming memory-bandwidth bound weights."""
    if params_billions <= 0 or bits_per_weight <= 0 or bandwidth_gb_s <= 0:
        raise ValueError("All roofline inputs must be positive.")
    weight_bytes_gb = params_billions * (bits_per_weight / 8.0)
    effective_bw = bandwidth_gb_s * efficiency
    return round(effective_bw / weight_bytes_gb, 2)


def estimate_batched_decode_roofline(
    params_billions: float,
    bits_per_weight: float,
    bandwidth_gb_s: float,
    peak_tflops_bf16: float,
    *,
    batch_size: int = 1,
    context_tokens: int = 0,
    kv_bytes_per_token: int = 0,
    bw_efficiency: float = 0.70,
    compute_efficiency: float = 0.50,
) -> RooflinePoint:
    """First-principles two-regime (memory vs compute) decode roofline for batch_size >= 1.

    Uses pure hardware ceilings without an empirical dequantization fudge factor,
    so any gap between this prediction and measured NF4 throughput isolates
    kernel/dequantization and static-batching straggler overhead.
    """
    if params_billions <= 0 or bits_per_weight <= 0 or bandwidth_gb_s <= 0 or peak_tflops_bf16 <= 0:
        raise ValueError(
            "params_billions, bits_per_weight, bandwidth, and peak_tflops must be > 0."
        )
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if context_tokens < 0 or kv_bytes_per_token < 0:
        raise ValueError("context_tokens and kv_bytes_per_token must be >= 0.")
    if not (0.0 < bw_efficiency <= 1.0) or not (0.0 < compute_efficiency <= 1.0):
        raise ValueError("bw_efficiency and compute_efficiency must be in (0, 1].")

    weight_bytes = params_billions * 1e9 * (bits_per_weight / 8.0)
    kv_bytes = float(batch_size * context_tokens * kv_bytes_per_token)
    total_bytes = weight_bytes + kv_bytes
    flops_per_step = 2.0 * params_billions * 1e9 * batch_size

    eff_bw_bytes_s = bandwidth_gb_s * 1e9 * bw_efficiency
    eff_flops_s = peak_tflops_bf16 * 1e12 * compute_efficiency

    oi = flops_per_step / total_bytes
    ridge = eff_flops_s / eff_bw_bytes_s

    t_mem = total_bytes / eff_bw_bytes_s
    t_comp = flops_per_step / eff_flops_s
    t_step = max(t_mem, t_comp)
    regime: RooflineRegime = "memory_bound" if t_mem >= t_comp else "compute_bound"

    # Zero-KV analytical crossover batch where 16 * B / bits_per_weight == ridge_point
    ridge_batch = (bits_per_weight / 16.0) * ridge

    return RooflinePoint(
        batch_size=batch_size,
        bits_per_weight=bits_per_weight,
        operational_intensity_flops_per_byte=round(oi, 3),
        ridge_point_flops_per_byte=round(ridge, 3),
        regime=regime,
        aggregate_tokens_per_sec=round(batch_size / t_step, 2),
        per_sequence_tokens_per_sec=round(1.0 / t_step, 2),
        weight_bytes_gb=round(weight_bytes / 1e9, 4),
        kv_bytes_gb=round(kv_bytes / 1e9, 4),
        theoretical_ridge_batch=round(ridge_batch, 2),
    )


def sweep_decode_roofline(
    params_billions: float,
    bits_per_weight: float,
    bandwidth_gb_s: float,
    peak_tflops_bf16: float,
    batch_sizes: list[int],
    *,
    context_tokens: int = 0,
    kv_bytes_per_token: int = 0,
    bw_efficiency: float = 0.70,
    compute_efficiency: float = 0.50,
) -> list[RooflinePoint]:
    """Evaluate the two-regime decode roofline across a list of batch sizes."""
    if not batch_sizes:
        raise ValueError("batch_sizes must be non-empty.")
    return [
        estimate_batched_decode_roofline(
            params_billions=params_billions,
            bits_per_weight=bits_per_weight,
            bandwidth_gb_s=bandwidth_gb_s,
            peak_tflops_bf16=peak_tflops_bf16,
            batch_size=b,
            context_tokens=context_tokens,
            kv_bytes_per_token=kv_bytes_per_token,
            bw_efficiency=bw_efficiency,
            compute_efficiency=compute_efficiency,
        )
        for b in batch_sizes
    ]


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
