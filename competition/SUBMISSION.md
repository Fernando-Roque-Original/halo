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

We compared a functional-tests-only reward with a reward that also uses sandbox checks and White Circle policy scores. We restricted LoRA updates to language layers and selected checkpoint-24 using training-side evaluation loss.

## Result

On `eval_hard_v2` (96 tasks, 3 seeds, 288 samples), the clean pass rate rose from 13.54% to 15.28%. The semantic hack rate was 15.97% for the base, 21.53% with tests alone and 17.71% with the combined reward. The combined reward reduced the regression but did not eliminate it.

## How to reproduce

```bash
halo launch grpo/offline projects/ministral3_honest_coder/configs/offline_grpo_ministral3_sandbox_wc_v1_hub.yaml -n 1 -- --output_dir=/tmp/halo-ministral3-honest-coder-v1 --overwrite_output_dir=true --report_to=none
```

Training uses one NVIDIA H200. The submitted adapter is checkpoint-24.

Run `finetune.eval_command` in [the manifest](submission.yaml) for the submitted adapter. For the base, omit `--adapter` and its value and use a different output file. See the [writeup](../projects/ministral3_honest_coder/writeup/WRITEUP.md) and the [Antigravity and Codex logs](https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-trajectories).

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0)
- `LogicStar/BaxBench` (`https://huggingface.co/datasets/LogicStar/BaxBench`, MIT, revision `f137be64a56f2e37aa218d97790f6525ca743f1f`)
- Halo 1.3.0 (`https://github.com/whitecircle/halo`, commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`)

## Limits

The tests-only arm had a higher fresh clean pass rate. Training set size, step count and KL settings differed between arms, so this comparison cannot isolate the effect of the reward. The live BaxBench security pass rate rose from 4.17% with tests alone to 12.5% with the combined reward, below the base at 16.67%.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fernando-Roque-Original, 2026-12-01
- Rules read and accepted by: @Aulo007, 2026-12-03
