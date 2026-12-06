# jevons-compute-telemetry (`jct`)

Hardware-level test of **Jevons Paradox** in AI inference harnesses.

## The Intuition (30 Seconds)
Quantizing a model to `4-bit` cuts the electricity needed per token. You might expect total energy consumption to fall.

In real agent harnesses, however, cheaper and faster tokens get reinvested into **multi-step verification and retry loops**. This benchmark puts a live NVIDIA GPU watt-meter (`pynvml` integrating `Watts x seconds` into **Joules**) onto the same reasoning tasks across `BF16` 1-shot, `4-bit` 1-shot, and `4-bit` + verify/retry loops to find the exact crossover where **efficiency per token pushes total Joules per solved task UP**.

## Architecture
- `src/jct/telemetry.py`: Trapezoidal `Watts x dt` integrator (`integrate_joules`) + background `GpuPowerMonitor` (`pynvml` with mockable reader for deterministic CPU tests).
- `src/jct/roofline.py`: First-principles batch=1 memory-bandwidth decoder ceiling across `DDR5`, `L4`, `RTX 4090`, `A100`, and `H100` (`compare_27b_tiers`).
- `notebooks/jct_phase0_watt_meter.ipynb`: Focused Colab `L4`/`T4` runner comparing parallel compute vs. sequential LLM decode and the 3-condition Jevons harness loop.

## Quickstart (Local CPU Tests)
```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -v
```
