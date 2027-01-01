# A100-40GB KV-Cache & FP8 Crossover Study

**Summary:** On one `NVIDIA A100-SXM4-40GB` (`400.0 W` board limit, `vLLM 0.35.0`, `c=16`, Qwen3-4B), marginal GPU-board energy per token for BF16 rose **2.38x** from `512->1024` (`0.15662 J/tok`) to `4096->8192` (`0.37215 J/tok`). Keeping the KV cache in BF16 caused AWQ-Marlin's lead over BF16 to shrink monotonically (`AWQ/BF16` rose from `0.601` to `0.837`). Switching only the KV cache to FP8 flattened that ratio to **`0.541-0.602`** through `8192` tokens (`-40.3%` vs. BF16 and `-28.7%` vs. AWQ-BF16 at `4096->8192`), and let `awq_kv_fp8` run `8192->16384` (`n=1`) at **`0.37096 J/tok`**, essentially the same energy per token that BF16 paid at half the context length (`4096->8192`).

![A100 KV-Cache Energy Tax and FP8 Crossover](assets/kv_crossover_a100.png)

## 1. Hardware & Run Metadata
- **GPU:** `NVIDIA A100-SXM4-40GB` (`400.0 W` enforced power limit, driver `580.82.07`)
- **Stack:** `vLLM 0.35.0`, `torch 2.14.0`, `transformers 5.24.1`
- **Model SHAs:**
  - `Qwen/Qwen3-4B`: `1cfa9a7208912126459214e8b04321603b3df60c`
  - `Qwen/Qwen3-4B-AWQ`: `74d4bd2bd4bff9cafc9345221320bffb08b406a3`
- **Design:** Fixed concurrency `c=16`, lengths `{512, 1024, 2048, 4096, 8192}`, `n=3` repeats across 3 arms (`45` main rows) plus 1 bonus `awq_kv_fp8` row at `L=16384` (`46` rows total). Both BF16-KV arms OOM at `16384` on 40 GB.
- **Data Integrity:** `0` preemptions, `0` unstable idle rows, `0` token-count mismatches (`gen_tokens == c * L`). Hardware energy counter vs. 10 Hz NVML power trace gap on runs >=30s (`n=19`): **`-0.23%` to `+0.26%`**.
- **Compute Spend:** `6.4075` Colab units at `9.59 units/hr`.

## 2. Verified Marginal Energy per Token (`c=16`, `[min, max]` for `n=3`)

| Band | `bf16_kv_bf16` J/tok | `awq_kv_bf16` J/tok | `awq_kv_fp8` J/tok | `AWQ/BF16` (model) | `AWQ+FP8/BF16` (model) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0->512` | `0.15809 [0.15268, 0.16884]` | `0.09890 [0.09145, 0.11343]` | `0.09518 [0.08742, 0.10985]` | `0.626` (`0.381`) | `0.602` (`0.345`) |
| `512->1024` | `0.15662 [0.13167, 0.17065]` | `0.09417 [0.07088, 0.10602]` | `0.08478 [0.06201, 0.09639]` | `0.601` (`0.457`) | `0.541` (`0.364`) |
| `1024->2048` | `0.19493 [0.19137, 0.19756]` | `0.13531 [0.13238, 0.13773]` | `0.11046 [0.10801, 0.11170]` | `0.694` (`0.541`) | `0.567` (`0.386`) |
| `2048->4096` | `0.25324 [0.25056, 0.25542]` | `0.19129 [0.18820, 0.19406]` | `0.14859 [0.14671, 0.15023]` | `0.755` (`0.650`) | `0.587` (`0.413`) |
| `4096->8192` | `0.37215 [0.37130, 0.37294]` | `0.31150 [0.31030, 0.31295]` | `0.22207 [0.22099, 0.22273]` | `0.837` (`0.763`) | `0.597` (`0.441`) |

- **Bonus `awq_kv_fp8` `8192->16384` (`n=1`):** `0.37096 J/tok` (`71,089.658 J`, `240.98 s`, `1,087.83 tok/s`, `294.98 W`, `0` preemptions).

## 3. Claim Boundaries & Honest Caveats
1. **System boundary:** NVML GPU-board energy during steady-state decode only (model load, compile, CPU, host RAM, storage, and cooling/PUE excluded). Do not describe these numbers as wall-plug or total system energy.
2. **Naive bandwidth model gap:** The simple `W/c + L*k` model predicted lower ratios than measured by `+0.07` to `+0.24`. Bandwidth explains the *direction* (shrinking AWQ lead, FP8 flattening), not the exact magnitude; fixed compute/launch/power-state terms narrow the real gain.
3. **Short-block warm-up noise:** At `L=512` (`4.6-6.5 s`), repeat spread was `10.2%-23.6%` due to first-block warm-up. At `L=4096-8192`, repeat spread tightened to `0.81%-3.57%`.
4. **Sample size:** Ranges are `[min, max]` over `n=3` repeats (not 95% confidence intervals). The `8192->16384` bonus row is `n=1`.
5. **Minor raw-log label note:** In `reports/kv_crossover_a100/units_spent.json`, the `16384`-token bonus run carries the string label `awq_kv_fp8_32k_bonus` from the notebook edit; the recorded length in `kv_crossover_rows.jsonl` and `kv_crossover_summary.json` is correctly `16384`.
6. **Accuracy follow-up completed (`reports/kv_fp8_accuracy_a100/`):** See Section 5 below.

## 5. Paired `MATH-500` Accuracy & Energy Follow-Up (Option A)

![MATH-500 Paired FP8 KV Accuracy and Energy per Correct Answer](assets/kv_fp8_accuracy_a100.png)

To verify whether `awq_kv_fp8` degrades math accuracy, all three arms were run on `HuggingFaceH4/MATH-500` (`n=500`, paired deterministic seeds via `derive_request_seed(0, task_id)`, `enable_thinking=True`, `T=0.6`, `top_p=0.95`, `top_k=20`, `c=16`, `max_tokens=8192`, `max_model_len=9216`, `0` preemptions, `3/3` idle stable, `13.0` Colab units total). Counter-vs-10 Hz trace gaps were `+0.013%` (`bf16_kv_bf16`), `-0.001%` (`awq_kv_bf16`), and `+0.026%` (`awq_kv_fp8`); all 6 SHA-256 hashes verified.

| Arm | Accuracy | Non-Trunc Acc | Trunc (`in_thinking`) | Mean Tok | Tok/s | `J/tok` | `J/correct` | vs. `bf16_kv_bf16` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `bf16_kv_bf16` | `422/500 (84.4%)` | `420/422 (99.53%)` | `78` (`65`) | `4,280.3` | `1,127.66` | `0.24531` | `1,244.08` | baseline |
| `awq_kv_bf16` | `424/500 (84.8%)` | `422/425 (99.29%)` | `75` (`62`) | `4,176.5` | `1,514.68` | `0.18194` | `896.08` | `-28.0%` J/correct (`1.34x`) |
| `awq_kv_fp8` | `424/500 (84.8%)` | `423/427 (99.06%)` | `73` (`62`) | `4,255.5` | `1,873.00` | `0.14129` | `709.03` | **`-43.0%` J/correct (`1.66x`)** |

- **Paired exact McNemar tests:**
  - `awq_kv_bf16 - bf16_kv_bf16`: `+0.40 pp` (`18` wins, `16` losses, `p = 0.8642`).
  - `awq_kv_fp8 - awq_kv_bf16`: **`+0.00 pp`** (`14` wins, `14` losses, `p = 1.0000`) — isolates FP8 KV at identical 4-bit weights; cut `J/correct` by **`-20.9%`** (`896.08 -> 709.03 J`) and raised throughput **`1.24x`**.
  - `awq_kv_fp8 - bf16_kv_bf16`: `+0.40 pp` (`18` wins, `16` losses, `p = 0.8642`).
- **Caveats:** Single sampling seed (`RUN_SEED=0`, `n=500`) detects no accuracy drop within this setup, but cannot rule out small sub-1-2 pp effects. Over 80% of all misses across all three arms were `truncated_in_thinking` at `max_tokens=8192` (`65 / 62 / 62`); uncensored `16k`-token runs were not tested for BF16 KV on 40 GB.

## 6. Reproduce Locally
```bash
uv run python scripts/reproduce_kv_crossover.py
uv run --with matplotlib --with numpy python scripts/generate_kv_crossover_plots.py
uv run python scripts/reproduce_kv_fp8_accuracy.py
uv run --with matplotlib --with numpy python scripts/generate_kv_fp8_accuracy_plots.py
```
Raw artifacts live in `reports/kv_crossover_a100/` (`gpu_lock.json`, `kv_crossover_rows.jsonl`, `kv_crossover_summary.json`, `manifest_meta.json`, `units_spent.json`, and 46 `.jsonl.gz` 10 Hz power traces).
