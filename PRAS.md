# PRAS.md: Code Ownership & Failure Modes (`jevons-compute-telemetry`)

## 1. Core Thesis & Boundary
`jevons-compute-telemetry` does **not** force synthetic retry loops in software and call that Jevons Paradox. Instead:
1. **Layer A (Hardware)** measures `r_e = E_success(4-bit) / E_success(BF16)` under controlled GPU power telemetry.
2. **Layer B (Economics)** computes the exact demand multiplier `m* = 1 / r_e` and critical price elasticity `eps*` where aggregate energy `E1 / E0 >= 1`.

## 2. Key Engineering Invariants
- **Stability Gate Before Every Block (`evaluate_stability`):** A block only starts once `20s` of NVML polling shows `|dT/dt| <= 0.1 C/s` and idle power spread `<= 5%` (`max_wait = 120s`). Without this, thermal throttling or residual boost clocks from the previous run bias the second block in a pair.
- **Counterbalanced `AB / BA / AB / BA / AB` Order:** Eliminates systematic warm-up / cache / thermal drift bias between `BF16` and `NF4` across all `5` pairs (`10` blocks, `600` evals).
- **Incremental vs. Gross Energy:** Idle GPU baseline (`~27-34 W` on `L4`) is subtracted per block (`incremental_joules = gross_joules - idle_watts * duration_sec`). Because `NF4` took `+29.05%` longer (`8,322.76 s` vs `6,449.06 s` across 5 blocks) due to `bitsandbytes` dequantization overhead at batch=1, `NF4` looks only `-5.73%` cheaper on gross Joules (`r_e_gross = 0.9427`) versus `-42.75%` cheaper on incremental compute Joules (`r_e_inc = 0.5725`). Reporting both prevents hiding latency-induced idle power burn.

## 3. Known Failure Modes & Honest Caveats
1. **Batch=1 Dequantization Overhead:** On `L4` with `bitsandbytes` `NF4`, `NF4` was `+29.05%` slower than `BF16` (`~18%` vs `~52%` mean GPU util). Weight-only quantization saves compute Joules, not necessarily wall-clock time, at batch=1 without fused CUDA kernels.
2. **`MATH` Truncation Ceiling (`max_new_tokens=768`):** Raising the cap from `512` to `768` fixed `GSM8K` (`0` truncations), while `MATH-20` still had `20` (`BF16`) and `15` (`NF4`) truncations across `5` blocks (`100` `MATH` prompts per precision).
3. **NVML Board-Level Power:** `pynvml` measures total board power (`GPU + VRAM + VRMs`), not isolated SM-core power, and polls discretely (`poll_interval_sec`), integrated via trapezoidal rule.
4. **Tight `10%` MDE Sizing:** Even with `N = 5` pairs (`mean diff = 395.60 J`, `sd = 72.42 J`), the `10%` MDE power formula computes `B_req = 6` pairs (`sd` rose slightly from `65.36 J` to `72.42 J`), though the actual observed `-42.75%` effect is over `4x` larger than `10%`.
