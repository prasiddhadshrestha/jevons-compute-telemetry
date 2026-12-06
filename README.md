# jevons-compute-telemetry (`jct`)

Hardware-level telemetry and economic sensitivity benchmark for **Jevons Paradox** in quantized LLM inference.

## The Intuition (30 Seconds)
Quantizing an LLM from `BF16` to `NF4 4-bit` cuts incremental energy per correct answer (`E_success`), even when dequantization slows wall-clock latency down.

Rather than forcing fake retry loops to manufacture a rebound, `jct` separates the problem into two clean layers:
- **Layer A (Hardware Watt-Meter):** Measure true GPU energy per verified correct answer (`E_success = incremental_joules / total_correct`) on an NVIDIA `L4` under a strict thermal stability gate (`|dT/dt| <= 0.1 C/s` and `<= 5%` idle power spread over `20s`) and counterbalanced `AB / BA / AB` pairs.
- **Layer B (Economic Rebound Model):** Given the measured engineering energy ratio `r_e = E_success(4-bit) / E_success(BF16)`, compute the exact break-even demand multiplier `m* = 1 / r_e` and critical price elasticity `eps* = ln(1 / r_e) / ln(p0 / p1)` where aggregate energy `E1 / E0 >= 1`.

## 3-Pair L4 Pilot Results (`Qwen3-4B`, `GSM8K-40 + MATH-20`)
Measured across `6` counterbalanced blocks (`3` `AB / BA / AB` pairs, `360` total task evaluations, `0` unstable blocks) in `reports/phase01_clean/`:

| Metric | `BF16` | `NF4 4-bit` | Delta |
|---|---|---|---|
| Total Duration (`3` blocks) | `3,846.54 s` | `4,957.17 s` | `+28.9%` slower |
| Gross Energy | `247,189.63 J` | `230,804.56 J` | `-6.6%` |
| Incremental Energy (above idle) | `127,154.89 J` | `68,189.38 J` | `-46.4%` |
| `E_success` (incremental) | `921.41 J` | `494.13 J` | **`r_e = 0.5363`** |
| `GSM8K-40` Accuracy (cov / trunc) | `90.0%` (`1.0` / `0`) | `87.5%` (`1.0` / `0`) | `-2.5 pp` |
| `MATH-20` Accuracy (cov / trunc) | `50.0%` (`0.85` / `12`) | `55.0%` (`0.85` / `9`) | `+5.0 pp` |
| Pooled Accuracy | `76.67%` (`46/60`) | `76.67%` (`46/60`) | Exact tie |

### Layer B Economic Thresholds (`r_e = 0.5363`)
- **Break-even demand multiplier:** `m* = 1.8646x` (savings vanish once demand grows by `86.5%`).
- **Critical price elasticity (`eps*`):**
  - `25%` price drop (`p1/p0 = 0.75`): `eps* = 2.1658`
  - `50%` price drop (`p1/p0 = 0.50`): `eps* = 0.8989`
  - `60%` price drop (`p1/p0 = 0.40`): `eps* = 0.6800`
  - `75%` price drop (`p1/p0 = 0.25`): `eps* = 0.4494`

*(Note: `summarize_pilot_blocks()` estimates `B_req = 5` pairs for `80%` power at a tight `10%` MDE; this archive reflects the `3`-pair L4 pilot.)*

## Architecture
- `src/jct/telemetry.py`: Trapezoidal `Watts x dt` integrator (`integrate_joules`), `compute_incremental_joules`, thermal/idle stability gate (`evaluate_stability`), and background `GpuPowerMonitor` (`pynvml`).
- `src/jct/eval_phase1.py`: Stratified `GSM8K` + `MATH` `\boxed{}` verifier (`verify_numeric_answer`), failure taxonomy (`classify_task_outcome`), and `summarize_pilot_blocks()` power/sizing aggregator.
- `src/jct/econ.py`: Layer B analytical rebound surface (`compute_breakeven_multiplier`, `compute_critical_elasticity`, `evaluate_rebound_point`, `summarize_phase1_economics`).
- `src/jct/roofline.py`: First-principles batch=1 memory-bandwidth decoder ceiling across `DDR5`, `L4`, `RTX 4090`, `A100`, and `H100` (`compare_27b_tiers`).
- `notebooks/jct_phase0_phase1_l4.ipynb`: Reproducible Colab `L4` runner (`max_new_tokens=768`, `AB / BA / AB` counterbalanced schedule).

## Quickstart (Local CPU Tests)
```bash
PYTHONPATH=src python -m pytest -v
```
