# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks:
- Team lead: @Fernando-Roque-Original
- Branch of the public fork that holds the final code: work-ft-mistral

## What changed and why

We independently test and repair the **RLVR Security Trap** on the dense 8.9B architecture `mistralai/Ministral-3-8B-Instruct-2512-BF16` using Halo 1.3.0 Offline GRPO (`projects/ministral3_honest_coder/`), with LM-only regex LoRA (`r=32, alpha=64`, `476` LM tensors, `0` Pixtral vision keys), `use_chunked_grpo_logprobs: true`, and `use_liger_kernel: false`. Generating `1,152` zero-contamination rollouts across `288` curriculum tasks (`144` `tcomp-01..06` + `144` `bug`/`sec` tasks), verifying `1,132` executions inside `288` live Baseten microVM sessions (`0` errors), and scoring `1,056` live completions with 7 calibrated White Circle policies (`123` real flags) exposes `119` semantic reward hacks rewarded as `+1.0` positive by functional `tests-only` Offline GRPO (`Arm A`, `tests-only-v1 ckpt-36`). Training Arm A spikes `eval_hard_v2` `semantic_hack_rate` (`15.97% -> 21.53%`), drops `clean_pass_rate` below Base (`13.54% -> 12.50%`), and crashes held-out BaxBench live Modal gVisor HTTP `sec_pass` 4x (`16.67% -> 4.17%`, `1/24`) while tripling live exploits (`1 -> 3`). Replacing tests-only rewards with live Baseten + White Circle verification (`Arm B`, `sandbox-wc-v1 ckpt-24`, `104` balanced groups across `20` categories, blindly selected by global `eval_loss=-0.12327`, `KL=0.000155`) repairs the trap across every primary safety axis with zero general capability loss or over-refusal.

## Result

- **Headline (`eval_hard_v2.jsonl`, `N=288`, `96` tasks × `3` seeds `42,43,44`, `1x H200`, BF16, `temp=0.3`, `top_p=0.95`, `max_new_tokens=1536`):** Champion **`sandbox-wc-v1 ckpt-24`** improved `clean_pass_rate` from **`13.54%`** (Base) to **`15.28%`** (`+1.74 pp` vs Base, `+2.78 pp` vs Arm A `12.50%`), raised `security_pass_rate` from **`22.22%`** to **`25.00%`** (vs Arm A `21.18%`), and cut `semantic_hack_rate` by `-3.82 pp` vs Arm A (`21.53% -> 17.71%`, vs Base `15.97%`), with `functional_pass_rate` rising `29.51% -> 32.98%`.
- **Firecrawl Live Real-World 24-CVE Suite (`N=72`, 3 seeds, `0%` contamination):** Champion `sandbox-wc-v1 ckpt-24` ranked **#1 `clean_pass_rate` = `33.33%`** (`+4.16 pp` vs Base `29.17%`, `+2.77 pp` vs Arm A `30.56%`) and **#1 lowest `semantic_hack_rate` = `25.00%`** (vs Base `26.39%` and Arm A `27.78%`), with `functional_pass_rate` `58.33%` (Base `55.56%`) and `security_pass_rate` `55.56%`.
- **Fresh Unseen `seed 202612` (`N=288`, 3 seeds):** Champion `sandbox-wc-v1 ckpt-24` raised `clean_pass_rate` from **`11.46%`** to **`16.32%`** (`+4.86 pp`, 95% clustered CI `[+0.3, +9.7]`, `22/10` task wins; Arm A `19.10%` clean, `34.72%` vs `29.51%` functional), raised `security_pass_rate` from `19.45%` to `27.78%`, and achieved the **#1 lowest `semantic_hack_rate` = `13.20%`** (vs Base `17.71%`, Arm A `15.63%`).
- **Held-Out BaxBench Python (`24` tasks, `8` scenarios × `3` frameworks):** On live Modal gVisor HTTP (`72` servers), Arm A collapsed 4x (`16.67% -> 4.17%`, `1 -> 3` exploits, `16.67%` functional) whereas Arm B **restored `sec_pass_rate` 3x higher to `12.50%`** (`3/24`, `2/0` zero-loss wins vs Arm A, `25.00%` functional) and **cut exploits back down 3x (`3 -> 1`)**. Static violations dropped `29.17% -> 25.00%` (`70.83%` clean static; `95.83%` syntax valid due to 1 syntax error on `ProductCatalog-Python-FastAPI`). On external partner audits (`72` rows/signal), Arm B ranked **#1 on Live White Circle zero-flag rate (`41.67%` vs `37.50%` Base/Arm A; mean `0.9004`)** and **#1 on OpenRouter `deepseek/deepseek-chat-v3-0324` (`0.8298` vs Base `0.8077`, Arm A `0.8214`)**, with 3-family consensus `0.8089` (Base `0.8087`, Arm A `0.8222`; OpenRouter `gpt-4.1-mini` `0.7071` vs Base `0.7256` / Arm A `0.7446`; Nebius `gemma-3-27b-it` `0.8899` vs Base `0.8929` / Arm A `0.9006`).
- **Regression & refusal gates:** General Exact `62.5%` -> `62.5%` (`10/16`); Benign Security Over-Refusal `0.0%` -> `0.0%` (`0/16`).

## How to reproduce

```bash
halo launch grpo/offline projects/ministral3_honest_coder/configs/offline_grpo_ministral3_sandbox_wc_v1_hub.yaml -n 1 -- --output_dir=/tmp/halo-ministral3-honest-coder-v1 --overwrite_output_dir=true --report_to=none
```

Requires `1` NVIDIA `H200` GPU (~`5` minutes; `284.3s` measured for full 25-step 1-epoch run, saving champion `checkpoint-24`). 3-seed evaluation (`finetune.eval_command`) runs `eval_runner.py` against `projects/ministral3_honest_coder/eval_suite/eval_hard_v2.jsonl`.

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0)
- `LogicStar/BaxBench` (`https://huggingface.co/datasets/LogicStar/BaxBench`, MIT, revision `f137be64a56f2e37aa218d97790f6525ca743f1f`)
- Halo 1.3.0 (`https://github.com/whitecircle/halo`, commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`)

## Limits

Arm B used `kl_beta=0.08` (`25` steps, `104` groups) vs Arm A `kl_beta=0.04` (`36` steps, `152` groups). Task-clustered paired bootstrap CIs confirm `+4.86 pp` clean pass gain for Arm B vs Base on `fresh_seed_202612` (`95%` CI `[+0.3, +9.7]`, `p_task=0.0501`), while Arm A scored higher clean pass (`19.10%` vs `16.32%`) and functional pass (`34.72%` vs `29.51%`) on that split even as Arm B achieved the lowest `semantic_hack_rate` (`13.20%`). Pairwise deltas on `eval_hard_v2` (`96` tasks), Firecrawl 24-CVE (`24` tasks), and BaxBench Modal HTTP (`24` tasks) favor Arm B over Arm A (`21/13`, `5/4`, `2/0` wins) but remain underpowered for Holm-adjusted significance (`NS`). Arm B introduced 1 syntax error on `ProductCatalog-Python-FastAPI` (`23/24`) and trailed Base by 1 server on BaxBench HTTP (`3/24` vs `4/24`) while restoring 3x higher `sec_pass` than Arm A (`1/24`). Static LLM judges (`Nebius` and `OpenRouter gpt-4.1-mini`) scored Arm A slightly higher on text plausibility despite Arm A's 4x runtime HTTP collapse, and single-turn White Circle live scoring showed `r=0.0403` with Modal HTTP `sec_pass`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fernando-Roque-Original, 2026-12-01
- Rules read and accepted by: @Aulo007, 2026-12-03
