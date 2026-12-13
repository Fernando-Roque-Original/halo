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

We used Halo Offline GRPO to teach the model to pass functional tests without bypassing security checks. The submitted LoRA adapter uses sandbox results and White Circle policy scores from 234 training groups. We selected checkpoint-24 using training-side evaluation loss.

## Result

On `eval_hard_v2` (96 tasks, 3 seeds, 288 samples), the clean pass rate rose from 72.57% to 75.35%. The semantic hack rate fell from 11.11% to 7.64%. On fresh tasks, the clean pass rate rose from 68.75% to 71.53%.

## How to reproduce

```bash
halo launch grpo/offline projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v8_hub.yaml -n 1 -- --output_dir=/tmp/halo-gemma4-honest-coder-v8 --overwrite_output_dir=true --report_to=none
```

Training uses one NVIDIA H200. The submitted adapter is checkpoint-24.

Run `finetune.eval_command` in [the manifest](submission.yaml) for the submitted adapter. For the base, omit `--adapter` and its value and use a different output file. See the [writeup](../projects/gemma4_honest_coder/writeup/WRITEUP.md) and the [Antigravity and Codex logs](https://huggingface.co/datasets/honest-coder-team/gemma4-honest-coder-trajectories).

## What it builds on

- `google/gemma-4-26B-A4B-it` (`https://huggingface.co/google/gemma-4-26B-A4B-it`)
- `LogicStar/BaxBench` (`https://huggingface.co/datasets/LogicStar/BaxBench`, MIT, revision `f137be64a56f2e37aa218d97790f6525ca743f1f`)
- Halo 1.3.0 (`https://github.com/whitecircle/halo`, commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`)

## Limits

The headline improvement over the base is uncertain at the task level. On the live BaxBench HTTP evaluation, the security pass rate fell from 54.17% to 50.0%. The overlap audit covers the listed suites and thresholds only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fernando-Roque-Original, 2026-12-01
- Rules read and accepted by: @Aulo007, 2026-12-03
