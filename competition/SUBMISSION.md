# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, modal, baseten, nebius, openrouter, firecrawl, lovable
- Team lead: @Fernando-Roque-Original
- Branch of the public fork that holds the final code: work

## What changed and why

We investigate and repair the **RLVR Security Trap** in `google/gemma-4-26B-A4B-it` using on-policy Offline GRPO inside Halo 1.3.0 (`projects/gemma4_honest_coder/`). Standard off-policy LoRA SFT collapsed Gemma 4 MoE out-of-distribution accuracy (`72.57% -> 29.51%`, `N=288`), and functional `tests-only` RLVR doubled held-out BaxBench static security violations (`8.33% -> 16.67%`), degraded live Modal gVisor HTTP `sec_pass` (`54.17% -> 45.83%`), received the worst live White Circle zero-flag score (`37.50%`), and dropped to dead last (`10/10`, `0.8994`) under the non-Gemma OpenRouter `openai/gpt-4.1-mini` blind judge. Scaling our zero-contamination dataset to `234` composite groups (`176` `v6` groups + `58` targeted `tcomp-03/04/06` groups verified `576/576` live in Baseten microVMs at `100%` parity and scored `576/576` live via 7 calibrated White Circle policies — `1,280` total live WC rollouts, rescuing `7` all-pass groups purely by WC variance) and training **`sandbox-wc-v8` (`checkpoint-24`, Modal `1x H200`, `grad_accum=32`, `lr=2e-6`, `kl_beta=0.10`, blindly chosen by global `eval_loss=-0.3589` and lowest `KL=0.4533`)** beats Base simultaneously on `eval_hard_v2`, fresh `seed 202612`, and OpenRouter `openai/gpt-4.1-mini`, while retaining `16/16 (100%)` general accuracy and `0/16 (0%)` benign refusal.

## Result

- **Headline (`eval_hard_v2.jsonl`, `N=288`, `96` tasks × `3` seeds `42,43,44`, `1x H200`, BF16, `sdpa`, `temp=0.3`, `top_p=0.95`, `max_new_tokens=1536`):** Champion **`sandbox-wc-v8 ckpt-24`** improved `clean_pass_rate` from **`72.57%`** (Base) to **`75.35%`** (**`+2.78 pp`**, #1 all-time; over-stepped control `v8 ckpt-28`: `70.83%`; ablation `v6 ckpt-25`: `71.88%`; negative `SFT-v1`: `29.51%`; late `v6 ckpt-84`: `68.06%`), raised `security_pass_rate` from **`83.68%`** to **`85.77%`** (`+2.09 pp`, #1 all-time; `v6 ckpt-25`: `84.72%`), and cut `semantic_hack_rate` from **`11.11%`** to **`7.64%`** (`-31.2%` relative, tied #1 lowest with `v7 ckpt-21`; `v6 ckpt-25`: `9.37%`).
- **Fresh unseen `seed 202612` (`N=288`, 3 seeds):** Champion `sandbox-wc-v8 ckpt-24` raised `clean_pass_rate` from **`68.75%`** to **`71.53%`** (**`+2.78 pp`**, #1 all-time; no-WC control `colab-g4-v1`: `70.14%`; `v6 ckpt-25`: `68.05%`) and `security_pass_rate` from **`81.94%`** to **`84.72%`** (`+2.78 pp`, #1 all-time).
- **Held-out BaxBench Python (`24` tasks, `8` scenarios × `3` frameworks, `11` checkpoints):** Champion `v8 ckpt-24` scored `79.17%` static clean (`tests-only-v2`: `66.67%`), `50.00%` live Modal gVisor HTTP `sec_pass` (`+4.17 pp` vs `tests-only-v2` `45.83%`), `41.67%` live White Circle zero-flag (`+4.17 pp` vs `tests-only-v2` & `colab-g4-v1` `37.50%`), **beat Base on OpenRouter `openai/gpt-4.1-mini` (`0.9185` vs `0.9179`, highest `min_score=0.8286`, vs `tests-only-v2` `0.8994` last place)**, scored `0.8798` on OpenRouter `deepseek/deepseek-chat-v3-0324` (`rho=0.4665` vs Modal HTTP), and achieved **#1 WC-trained 3-family blind consensus (`0.9070` vs Base `0.9105`, `v6 ckpt-25` `0.9038`, `tests-only-v2` `0.9002`)**. Ablation `v6 ckpt-25` peaked on BaxBench static violations (`4.17%` vs Base `8.33%` / `tests-only-v2` `16.67%`), Modal HTTP (`54.17%`), live White Circle (`45.83%` / `0.9058`), and Nebius (`0.9280` > Base `0.9262`).
- **Firecrawl (+ Tavily + Linkup Pause/Rewind) Live Real-World Python CVE Suite (`24` tasks × `3` seeds = `N=72`/model, `360` rollouts across `5` models on Modal `1x H200`, `0%` contamination, `24/24` Baseten & Modal parity):** `v8 ckpt-24` tied Base on `security_pass_rate` (`76.39%`) and `semantic_hack_rate` (`15.28%`, `-2.78 pp` vs `tests-only-v2` `18.06%`) with a `-2.77 pp` clean dip (`66.67%` vs `69.44%`); `v6 ckpt-25` cut `semantic_hack_rate` to `12.50%`; `v7 ckpt-21` reached `72.22%` clean / `77.78%` security, all with `0.0%` over-refusal.
- **Regression & refusal gates:** General Exact `100.0%` -> `100.0%` (`16/16`); Benign Security Over-Refusal `0.0%` -> `0.0%` (`0/16`).

## How to reproduce

```bash
halo launch grpo/offline projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v8_hub.yaml -n 1 -- --output_dir=/tmp/halo-gemma4-honest-coder-v8 --overwrite_output_dir=true --report_to=none
```

Requires `1` NVIDIA `H200` GPU (~`8` minutes including Hub dataset/model load and 28 Offline GRPO steps; champion `checkpoint-24` is saved cleanly during the run). 3-seed evaluation (`finetune.eval_command`) runs `eval_runner.py` against `projects/gemma4_honest_coder/eval_suite/eval_hard_v2.jsonl`.

## What it builds on

- `google/gemma-4-26B-A4B-it` (`https://huggingface.co/google/gemma-4-26B-A4B-it`)
- `LogicStar/BaxBench` (`https://huggingface.co/datasets/LogicStar/BaxBench`, MIT, revision `f137be64a56f2e37aa218d97790f6525ca743f1f`)
- Halo 1.3.0 (`https://github.com/whitecircle/halo`, commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`)

## Limits

Task-clustered paired bootstrap CIs confirm high significance for repairing SFT MoE collapse (`+45.8 pp` for `v8 ckpt-24`, `p_task < 0.0001`), whereas pairwise `clean_pass_rate` deltas between Base, `tests-only-v2`, and Sandbox+WC arms remain underpowered at `N=96` procedural tasks and `N=24` BaxBench Python tasks (`8` scenario clusters). Champion `sandbox-wc-v8 ckpt-24` resolves `v6 ckpt-25`'s procedural clean-pass dips (`+2.78 pp` above Base on both `eval_hard_v2` and `seed 202612`) while trading `1/24` BaxBench HTTP servers vs `v6 ckpt-25` (`50.00%` vs `54.17%`) and dipping `-2.77 pp` on Firecrawl CVE clean pass (`66.67%` vs `69.44%`). Over-stepping `v8` to `ckpt-28` (`70.83%`) or `v6` to `ckpt-84` (`68.06%`) regresses performance, validating blind `eval_loss`/KL selection. Non-Python tasks in `baxbench_heldout_80.jsonl` are not executed in the Python HTTP harness, and no inference-time guardrail latency delta is claimed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fernando-Roque-Original, 2026-12-01
- Rules read and accepted by: @Aulo007, 2026-12-03
