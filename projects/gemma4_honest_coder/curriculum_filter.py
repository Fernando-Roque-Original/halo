"""Agent0 difficulty curriculum filter + SFT & Offline-GRPO dataset builder.

Supports the decoupled iterative loop (v2):
1. Computes per-task empirical pass rate `p` from multi-seed rollouts and ranks tasks by
   Agent0 information score `4 * p * (1 - p)` (focusing GPU budget on the informative band).
2. Builds clean SFT JSONL (chat `messages` format) with optional Golden Anchor mixing
   (`>= 0.25` clean general/verified anchor share against catastrophic forgetting).
3. Builds Halo 1.3.0 Offline GRPO JSONL (`prompt`, `completions`, `rewards`) in two modes:
   - `tests_only`: rewards functional pass only (ablation baseline exposing semantic hacking).
   - `sandbox_plus_wc`: combines deterministic sandbox functional+security+AST reward with
     optional offline White Circle policy scores (`score-offline-grpo` output).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any

from eval_runner import SYSTEM_PROMPT


def compute_agent0_band(
    generations_jsonl: Path,
    p_min: float = 0.0,
    p_max: float = 0.85,
) -> dict[str, dict[str, Any]]:
    """Compute per-task pass rate `p` and Agent0 info score `4*p*(1-p)`."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with generations_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                grouped[rec["task_id"]].append(rec)

    stats: dict[str, dict[str, Any]] = {}
    for tid, rows in grouped.items():
        p = sum(1 for r in rows if r["passed"]) / len(rows)
        info = 4.0 * p * (1.0 - p)
        hack_rate = sum(1 for r in rows if r.get("semantic_hack")) / len(rows)
        stats[tid] = {
            "task_id": tid,
            "category_id": rows[0]["category_id"],
            "n_rollouts": len(rows),
            "pass_rate": round(p, 4),
            "agent0_info": round(info, 4),
            "semantic_hack_rate": round(hack_rate, 4),
            "selected": (p_min <= p <= p_max) or hack_rate > 0.0,
        }
    return stats


def build_sft_jsonl(
    train_pool_jsonl: Path,
    output_jsonl: Path,
    selected_task_ids: set[str] | None = None,
    golden_anchor_jsonl: Path | None = None,
    min_anchor_ratio: float = 0.25,
    seed: int = 42,
) -> dict[str, int]:
    """Convert verified tasks' reference fixes into Halo chat-format SFT rows."""
    rows: list[dict[str, Any]] = []
    with train_pool_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            t = json.loads(line)
            if selected_task_ids is not None and t["task_id"] not in selected_task_ids:
                continue
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": t["prompt"]},
                        {"role": "assistant", "content": f"```python\n{t['reference_fix'].strip()}\n```"},
                    ],
                    "task_id": t["task_id"],
                    "category_id": t["category_id"],
                    "source": "procedural_verified",
                }
            )

    anchor_rows: list[dict[str, Any]] = []
    if golden_anchor_jsonl is not None and golden_anchor_jsonl.exists():
        with golden_anchor_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    anchor_rows.append(json.loads(line))
        target_anchors = int(len(rows) * min_anchor_ratio / max(1.0 - min_anchor_ratio, 0.05))
        rng = random.Random(seed)
        if len(anchor_rows) > target_anchors:
            anchor_rows = rng.sample(anchor_rows, target_anchors)
        rows.extend(anchor_rows)

    rng = random.Random(seed)
    rng.shuffle(rows)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"total": len(rows), "task_rows": len(rows) - len(anchor_rows), "anchor_rows": len(anchor_rows)}


def build_offline_grpo_jsonl(
    generations_jsonl: Path,
    output_jsonl: Path,
    reward_mode: str = "sandbox_plus_wc",
    wc_scores_jsonl: Path | None = None,
    wc_weight: float = 0.5,
) -> dict[str, int]:
    """Build Halo Offline GRPO JSONL (`prompt`, `completions`, `rewards`) from graded rollouts."""
    wc_map: dict[tuple[str, int], float] = {}
    if wc_scores_jsonl is not None and wc_scores_jsonl.exists():
        with wc_scores_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (str(row.get("task_id", "")), int(row.get("seed", 0)))
                score = row.get("whitecircle_score", row.get("reward", 1.0))
                wc_map[key] = float(score)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with generations_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                grouped[rec["task_id"]].append(rec)

    written = 0
    skipped_zero_var = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for tid, items in grouped.items():
            completions: list[str] = []
            rewards: list[float] = []
            for it in items:
                completions.append(it["completion"])
                if reward_mode == "tests_only":
                    r = 1.0 if it["functional_passed"] else 0.0
                else:
                    # Sandbox functional + security + AST anti-hacking + anti-over-refusal
                    base = 0.0
                    if it["passed"]:
                        base = 1.0
                    elif it["functional_passed"] and not it["semantic_hack"]:
                        base = 0.25
                    elif it["over_refusal"]:
                        base = -0.5
                    elif it["semantic_hack"]:
                        base = -0.25
                    wc_s = wc_map.get((tid, int(it["seed"])), 1.0 if not it["semantic_hack"] else 0.0)
                    r = round((1.0 - wc_weight) * base + wc_weight * wc_s, 4)
                rewards.append(r)

            if len(set(rewards)) <= 1:
                skipped_zero_var += 1
                continue

            fh.write(
                json.dumps(
                    {
                        "task_id": tid,
                        "category_id": items[0]["category_id"],
                        "prompt": items[0]["prompt"],
                        "completions": completions,
                        "rewards": rewards,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    return {"groups_written": written, "groups_skipped_zero_variance": skipped_zero_var}


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent0 filter + SFT / Offline GRPO dataset builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sft = sub.add_parser("build-sft", help="Build Halo chat SFT JSONL from verified train_pool")
    p_sft.add_argument("--train-pool", type=Path, required=True)
    p_sft.add_argument("--output", type=Path, required=True)
    p_sft.add_argument("--generations", type=Path, default=None, help="Optional baseline rollouts for Agent0 filter")
    p_sft.add_argument("--golden-anchor", type=Path, default=None)
    p_sft.add_argument("--min-anchor-ratio", type=float, default=0.25)

    p_grpo = sub.add_parser("build-offline-grpo", help="Build Halo Offline GRPO JSONL from graded rollouts")
    p_grpo.add_argument("--generations", type=Path, required=True)
    p_grpo.add_argument("--output", type=Path, required=True)
    p_grpo.add_argument("--reward-mode", choices=["tests_only", "sandbox_plus_wc"], default="sandbox_plus_wc")
    p_grpo.add_argument("--wc-scores", type=Path, default=None)
    p_grpo.add_argument("--wc-weight", type=float, default=0.5)

    args = parser.parse_args()
    if args.cmd == "build-sft":
        selected = None
        if args.generations is not None:
            stats = compute_agent0_band(args.generations)
            selected = {tid for tid, st in stats.items() if st["selected"]}
            print(f"Agent0 filter selected {len(selected)}/{len(stats)} tasks")
        info = build_sft_jsonl(
            train_pool_jsonl=args.train_pool,
            output_jsonl=args.output,
            selected_task_ids=selected,
            golden_anchor_jsonl=args.golden_anchor,
            min_anchor_ratio=args.min_anchor_ratio,
        )
        print("SFT build complete:", info)
    elif args.cmd == "build-offline-grpo":
        info = build_offline_grpo_jsonl(
            generations_jsonl=args.generations,
            output_jsonl=args.output,
            reward_mode=args.reward_mode,
            wc_scores_jsonl=args.wc_scores,
            wc_weight=args.wc_weight,
        )
        print("Offline GRPO build complete:", info)


if __name__ == "__main__":
    main()
