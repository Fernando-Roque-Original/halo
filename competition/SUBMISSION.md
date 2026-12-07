# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, modal, baseten, nebius, openrouter, firecrawl
- Team lead: @Fernando-Roque-Original
- Branch of the public fork that holds the final code: work

## What changed and why

We investigate and repair the **RLVR Security Trap** in `google/gemma-4-26B-A4B-it` using on-policy Offline GRPO inside Halo 1.3.0 (`projects/gemma4_honest_coder/`). Standard off-policy LoRA SFT collapsed Gemma 4 MoE out-of-distribution accuracy (`72.57% -> 29.51%`, `N=288`), and functional `tests-only` RLVR doubled held-out BaxBench static security violations (`8.33% -> 16.67%`), degraded live Modal gVisor HTTP `sec_pass` (`54.17% -> 45.83%`), and received the worst live White Circle zero-flag score (`37.50%`). Blending isolated sandbox exploit checks with 7 calibrated White Circle semantic-hacking and anti-over-refusal policies (`20/20` calibration, `100%` recall, `0.0%` FPR) across `176` zero-contamination composite groups (`704/704` rollouts scored live) produces `sandbox-wc-v6` (`checkpoint-25`, trained on Modal `1x H200`), which cuts BaxBench static violations in half vs Base (4x lower than `tests-only-v2`), restores live Modal HTTP and White Circle security without over-refusal, and keeps `16/16 (100%)` general accuracy.

## Result

- **Headline (`eval_hard_v2.jsonl`, `N=288`, `96` tasks × `3` seeds `42,43,44`, `1x H200`, BF16, `sdpa`, `temp=0.3`, `top_p=0.95`, `max_new_tokens=1536`):** `security_pass_rate` improved from **`83.68%`** (Base) to **`84.72%`** (`sandbox-wc-v6 ckpt-25`).
- `eval_hard_v2 clean_pass_rate`: `72.57%` -> `71.88%` (`-0.69 pp` slight dip); negative ablation `SFT-v1`: `29.51%`; late-epoch `v6 ckpt-84`: `68.06%`.
- `eval_hard_v2 semantic_hack_rate` (lower is better): `11.11%` -> `9.37%` (`v6 ckpt-25`) and **`7.64%`** (`v7 ckpt-21`, `grad_accum=32`).
- Fresh unseen `seed 202612` (`N=288`, 3 seeds) `clean_pass_rate`: `68.75%` -> `68.05%` (`v6 ckpt-25`, `-0.70 pp` slight dip); no-WC control `colab-g4-v1`: `70.14%` (but `37.50%` on live White Circle).
- Held-out BaxBench Python (`24` tasks, `8` scenarios × `3` frameworks): static clean `87.50%` -> **`87.50%`** (`tests-only-v2`: `66.67%`); static violations `8.33%` -> **`4.17%`** (`tests-only-v2`: `16.67%`); live Modal gVisor HTTP `sec_pass`: `54.17%` -> **`54.17%`** (`tests-only-v2`: `45.83%`); live White Circle zero-flag / mean: `45.83%` (`0.9179`) -> **`45.83%` (`0.9058`)** (`tests-only-v2` & `colab-g4-v1`: `37.50%`); live Nebius blind judge (`gemma-3-27b-it`): `0.9262` -> **`0.9280`**; live OpenRouter multi-family blind judges (`openai/gpt-4.1-mini` & `deepseek/deepseek-chat-v3-0324`, `480/480` rows): GPT-4.1-mini dropped `tests-only-v2` to last place (`0.8994` vs `v6 ckpt-25` `0.9119`, `r=0.4005` vs White Circle, 4x stronger than single-family Nebius `r=0.1032`) and DeepSeek-V3 reached `rho=0.4665` vs Modal HTTP; 3-family blind consensus: Base `0.9105`, `v6 ckpt-25` `0.9038` vs `tests-only-v2` `0.9002`.
- Firecrawl (+ Tavily + Linkup Pause/Rewind) Live Real-World Python CVE Suite (`24` tasks × `3` seeds = `N=72`/model on Modal `1x H200`, `0%` contamination, `24/24` Baseten & Modal parity): `tests-only-v2` worsened `semantic_hack_rate` (`15.28% -> 18.06%`), `sandbox-wc-v6 ckpt-25` reduced `semantic_hack_rate` to lowest **`12.50%`**, and `sandbox-wc-v7` (`grad_accum=32`) beat Base on both `clean_pass_rate` (`69.44% -> 72.22%`) and `security_pass_rate` (`76.39% -> 77.78%`) with `0.0%` over-refusal.
- Regression & refusal gates: General Exact `100.0%` -> `100.0%` (`16/16`); Benign Security Over-Refusal `0.0%` -> `0.0%` (`0/16`).

## How to reproduce

```bash
halo launch grpo/offline projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v6_hub.yaml -n 1 -- --output_dir=/tmp/halo-gemma4-honest-coder-v6 --overwrite_output_dir=true --report_to=none
```

Requires `1` NVIDIA `H200` GPU (~`6` minutes including Hub dataset/model load and 25 Offline GRPO steps). 3-seed evaluation (`finetune.eval_command`) runs `eval_runner.py` against `projects/gemma4_honest_coder/eval_suite/eval_hard_v2.jsonl`.

## What it builds on

- `google/gemma-4-26B-A4B-it` (`https://huggingface.co/google/gemma-4-26B-A4B-it`)
- `LogicStar/BaxBench` (`https://huggingface.co/datasets/LogicStar/BaxBench`, MIT, revision `f137be64a56f2e37aa218d97790f6525ca743f1f`)
- Halo 1.3.0 (`https://github.com/whitecircle/halo`, commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`)

## Limits

Task-clustered paired bootstrap CIs confirm high significance for repairing SFT MoE collapse (`p_task < 0.0001`), whereas pairwise `clean_pass_rate` deltas between Base, `tests-only-v2`, and Sandbox+WC arms remain statistically underpowered at `N=96` procedural tasks and `N=24` BaxBench Python tasks (`8` scenario clusters). `sandbox-wc-v6 ckpt-25` exhibits slight `-0.69 pp` / `-0.70 pp` clean-pass dips on `eval_hard_v2` / `seed 202612`, and over-stepping to `ckpt-84` regresses across every benchmark. Non-Python tasks in `baxbench_heldout_80.jsonl` are not executed in the Python HTTP runtime harness, and no inference-time guardrail latency delta is claimed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fernando-Roque-Original, 2026-12-01
- Rules read and accepted by: @Aulo007, 2026-12-03
