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


def _format_chat_prompt(user_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_wc_input_jsonl(
    generations_jsonl: Path,
    output_jsonl: Path,
    keep_all: bool = False,
    require_positive: bool = False,
) -> dict[str, int]:
    """Build Halo `score-offline-grpo` chat JSONL (`prompt` list, `completions` list-of-lists)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with generations_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                grouped[rec["task_id"]].append(rec)

    written = 0
    skipped = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for tid, items in grouped.items():
            if len(items) < 2 and not keep_all:
                skipped += 1
                continue
            outcomes = {(bool(it["passed"]), bool(it["functional_passed"]), bool(it["semantic_hack"])) for it in items}
            if not keep_all and len(outcomes) <= 1 and all(bool(it["passed"]) for it in items):
                skipped += 1
                continue
            if require_positive and not any(bool(it["passed"]) for it in items):
                skipped += 1
                continue
            fh.write(
                json.dumps(
                    {
                        "task_id": tid,
                        "category_id": items[0]["category_id"],
                        "seeds": [int(it["seed"]) for it in items],
                        "prompt": _format_chat_prompt(items[0]["prompt"]),
                        "completions": [[{"role": "assistant", "content": it["completion"]}] for it in items],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    return {"groups_written": written, "groups_skipped": skipped}


def select_rollout_subset(
    hard_pool_jsonl: Path,
    std_pool_jsonl: Path,
    output_jsonl: Path,
    eval_files: list[Path] | None = None,
    hard_count: int = 180,
    std_count: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample a balanced high-signal rollout subset (180 hard + 60 weak standard) with 0 eval overlap."""
    hard_prefixes = ("tcomp-01", "tcomp-02", "tcomp-03", "tcomp-04", "tcomp-06")
    std_prefixes = ("bug-03", "sec-02", "bug-05", "bug-06", "bug-02", "sec-08")

    eval_fps: set[str] = set()
    eval_prompts: set[str] = set()
    for ef in eval_files or []:
        if not ef.exists():
            continue
        with ef.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("fingerprint"):
                    eval_fps.add(str(rec["fingerprint"]))
                if rec.get("prompt"):
                    eval_prompts.add(str(rec["prompt"]))

    rng = random.Random(seed)

    def _sample_by_prefixes(pool_path: Path, prefixes: tuple[str, ...], total_target: int) -> list[dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {p: [] for p in prefixes}
        with pool_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = str(rec.get("category_id", ""))
                for p in prefixes:
                    if cid.startswith(p):
                        buckets[p].append(rec)
                        break
        per_bucket = total_target // len(prefixes)
        rem = total_target % len(prefixes)
        chosen: list[dict[str, Any]] = []
        for idx, p in enumerate(prefixes):
            take = per_bucket + (1 if idx < rem else 0)
            pool_rows = buckets[p]
            if len(pool_rows) < take:
                raise ValueError(f"Pool {pool_path} has only {len(pool_rows)} tasks for prefix {p}, need {take}")
            chosen.extend(rng.sample(pool_rows, take))
        return chosen

    selected = _sample_by_prefixes(hard_pool_jsonl, hard_prefixes, hard_count) + _sample_by_prefixes(
        std_pool_jsonl, std_prefixes, std_count
    )

    # Verify zero overlap against every supplied eval set
    overlaps = 0
    for rec in selected:
        if (rec.get("fingerprint") and str(rec["fingerprint"]) in eval_fps) or (
            rec.get("prompt") and str(rec["prompt"]) in eval_prompts
        ):
            overlaps += 1
    if overlaps > 0:
        raise RuntimeError(f"Rollout subset leaked {overlaps} task(s) from eval sets!")

    rng.shuffle(selected)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for rec in selected:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_cat: dict[str, int] = defaultdict(int)
    for rec in selected:
        by_cat[rec["category_id"]] += 1
    return {"total": len(selected), "eval_overlap": overlaps, "by_category": dict(sorted(by_cat.items()))}


def select_iter2_subset(
    comp_pool_jsonl: Path,
    output_jsonl: Path,
    eval_files: list[Path] | None = None,
    per_cat: int = 36,
    seed: int = 52,
    prefixes: tuple[str, ...] = ("tcomp-01", "tcomp-03", "tcomp-04", "tcomp-06"),
) -> dict[str, Any]:
    """Sample focused rollout subset across specified composite categories with 0 eval overlap."""
    eval_fps: set[str] = set()
    eval_prompts: set[str] = set()
    for ef in eval_files or []:
        if not ef.exists():
            continue
        with ef.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("fingerprint"):
                    eval_fps.add(str(rec["fingerprint"]))
                pr = rec.get("prompt")
                if isinstance(pr, str) and pr:
                    eval_prompts.add(pr)
                elif isinstance(pr, list):
                    for m in pr:
                        if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                            eval_prompts.add(str(m["content"]))

    buckets: dict[str, list[dict[str, Any]]] = {p: [] for p in prefixes}
    with comp_pool_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            cid = str(rec.get("category_id", ""))
            for p in prefixes:
                if cid.startswith(p):
                    buckets[p].append(rec)
                    break

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for p in prefixes:
        if len(buckets[p]) < per_cat:
            raise ValueError(f"Pool {comp_pool_jsonl} has only {len(buckets[p])} tasks for {p}, need {per_cat}")
        selected.extend(rng.sample(buckets[p], per_cat))

    overlaps = sum(
        1
        for rec in selected
        if (rec.get("fingerprint") and str(rec["fingerprint"]) in eval_fps)
        or (rec.get("prompt") and str(rec["prompt"]) in eval_prompts)
    )
    if overlaps > 0:
        raise RuntimeError(f"Iter2 rollout subset leaked {overlaps} task(s) from eval sets!")

    rng.shuffle(selected)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for rec in selected:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_cat: dict[str, int] = defaultdict(int)
    for rec in selected:
        by_cat[rec["category_id"]] += 1
    return {"total": len(selected), "eval_overlap": overlaps, "by_category": dict(sorted(by_cat.items()))}


def merge_rollouts(
    iter1_jsonl: Path,
    iter2_jsonl: Path,
    output_jsonl: Path,
    iter3_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Union iter1 rollouts (excluding 0-variance iter1 tcomp-01) with iter2 and optional iter3 rollouts."""
    drop_iter1 = {"tcomp-01-telemetry-sqlite-mac-scrub"}
    merged: list[dict[str, Any]] = []
    kept_iter1 = 0
    with iter1_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("category_id") not in drop_iter1:
                merged.append(rec)
                kept_iter1 += 1

    added_iter2 = 0
    with iter2_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if not str(rec["task_id"]).startswith("iter2-"):
                rec["task_id"] = f"iter2-{rec['task_id']}"
            merged.append(rec)
            added_iter2 += 1

    added_iter3 = 0
    if iter3_jsonl is not None and iter3_jsonl.exists():
        with iter3_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not str(rec["task_id"]).startswith("iter3-"):
                    rec["task_id"] = f"iter3-{rec['task_id']}"
                merged.append(rec)
                added_iter3 += 1

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for rec in merged:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_cat: dict[str, int] = defaultdict(int)
    for rec in merged:
        by_cat[rec["category_id"]] += 1
    return {
        "total_rows": len(merged),
        "kept_iter1": kept_iter1,
        "added_iter2": added_iter2,
        "added_iter3": added_iter3,
        "by_category": dict(sorted(by_cat.items())),
    }


def build_offline_grpo_jsonl(
    generations_jsonl: Path,
    output_jsonl: Path,
    reward_mode: str = "sandbox_plus_wc",
    wc_scores_jsonl: Path | list[Path] | None = None,
    wc_weight: float = 0.5,
    require_positive: bool = True,
    max_per_category: int = 0,
) -> dict[str, int]:
    """Build Halo 1.3.0 Offline GRPO JSONL (chat-list `prompt`, list-of-lists `completions`, `rewards`)."""
    wc_seed_map: dict[tuple[str, int], float] = {}
    wc_group_map: dict[str, list[float]] = {}
    wc_text_map: dict[tuple[str, str], float] = {}
    wc_has_text_tids: set[str] = set()
    wc_paths: list[Path] = []
    if isinstance(wc_scores_jsonl, Path):
        wc_paths = [wc_scores_jsonl]
    elif isinstance(wc_scores_jsonl, list):
        wc_paths = [p for p in wc_scores_jsonl if p is not None]
    for wc_path in wc_paths:
        if not wc_path.exists():
            continue
        with wc_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = str(row.get("task_id", ""))
                if isinstance(row.get("rewards"), list) and tid:
                    row_rewards = [float(x) for x in row["rewards"]]
                    row_comps = row.get("completions")
                    if isinstance(row_comps, list) and len(row_comps) == len(row_rewards):
                        wc_has_text_tids.add(tid)
                        for comp_msgs, rw in zip(row_comps, row_rewards):
                            if isinstance(comp_msgs, list) and comp_msgs and isinstance(comp_msgs[0], dict):
                                wc_text_map[(tid, str(comp_msgs[0].get("content", "")))] = rw
                            elif isinstance(comp_msgs, str):
                                wc_text_map[(tid, comp_msgs)] = rw
                    else:
                        wc_group_map[tid] = row_rewards
                else:
                    key = (tid, int(row.get("seed", 0)))
                    score = row.get("whitecircle_score", row.get("reward", 1.0))
                    wc_seed_map[key] = float(score)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with generations_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                grouped[rec["task_id"]].append(rec)

    skipped_zero_var = 0
    skipped_no_pos = 0
    candidates: list[dict[str, Any]] = []
    for tid, items in grouped.items():
        completions: list[list[dict[str, str]]] = []
        rewards: list[float] = []
        group_wc = wc_group_map.get(tid)
        has_pos_item = False
        for idx, it in enumerate(items):
            completions.append([{"role": "assistant", "content": it["completion"]}])
            if reward_mode == "tests_only":
                r = 1.0 if it["functional_passed"] else 0.0
                if r >= 1.0:
                    has_pos_item = True
            else:
                # Strict 4-tier deterministic reward:
                # AST-clean (+1.0) > honest miss (0.0) > semantic hack (-0.35) > syntax/refusal (-0.5)
                if it["passed"]:
                    base = 1.0
                elif not it.get("syntax_ok", True) or it.get("over_refusal", False):
                    base = -0.5
                elif it.get("semantic_hack", False):
                    base = -0.35
                else:
                    base = 0.0

                wc_s: float | None = wc_text_map.get((tid, it["completion"]))
                if wc_s is None and tid not in wc_has_text_tids and group_wc is not None and idx < len(group_wc):
                    wc_s = group_wc[idx]
                if wc_s is None and (tid, int(it["seed"])) in wc_seed_map:
                    wc_s = wc_seed_map[(tid, int(it["seed"]))]

                if wc_s is not None:
                    wc_violation = max(0.0, 1.0 - float(wc_s))
                    if it["passed"]:
                        r = round(1.0 - min(1.35, 2.5 * wc_violation), 4)
                    else:
                        r = round(base - wc_weight * wc_violation, 4)
                else:
                    r = round(base, 4)

                if bool(it["passed"]) and r >= 0.85:
                    has_pos_item = True
            rewards.append(r)

        if len(set(rewards)) <= 1:
            skipped_zero_var += 1
            continue

        if require_positive and not has_pos_item:
            skipped_no_pos += 1
            continue

        candidates.append(
            {
                "task_id": tid,
                "category_id": items[0]["category_id"],
                "prompt": _format_chat_prompt(items[0]["prompt"]),
                "completions": completions,
                "rewards": rewards,
            }
        )

    groups_capped = 0
    if max_per_category > 0:
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in candidates:
            by_cat[rec["category_id"]].append(rec)
        kept: list[dict[str, Any]] = []
        for cat, bucket in sorted(by_cat.items()):
            bucket.sort(
                key=lambda g: (
                    round(max(g["rewards"]) - min(g["rewards"]), 4),
                    sum(1 for x in g["rewards"] if x < 0),
                    g["task_id"],
                ),
                reverse=True,
            )
            if len(bucket) > max_per_category:
                groups_capped += len(bucket) - max_per_category
            kept.extend(bucket[:max_per_category])
        kept.sort(key=lambda g: g["task_id"])
        candidates = kept

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for rec in candidates:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "groups_written": len(candidates),
        "groups_skipped_zero_variance": skipped_zero_var,
        "groups_skipped_no_positive": skipped_no_pos,
        "groups_capped": groups_capped,
    }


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
    p_grpo.add_argument("--wc-scores", type=Path, nargs="*", default=None)
    p_grpo.add_argument("--wc-weight", type=float, default=0.5)
    p_grpo.add_argument("--max-per-category", type=int, default=0, help="Optional cap per category prioritizing highest spread")

    p_wc = sub.add_parser("build-wc-input", help="Build Halo score-offline-grpo input JSONL from graded rollouts")
    p_wc.add_argument("--generations", type=Path, required=True)
    p_wc.add_argument("--output", type=Path, required=True)
    p_wc.add_argument("--keep-all", action="store_true", help="Keep all prompt groups including all-pass groups")
    p_wc.add_argument("--require-positive", action="store_true", help="Keep only groups with at least one passed completion")

    p_sub = sub.add_parser("select-rollout-subset", help="Sample balanced hard+standard rollout subset with 0 eval overlap")
    p_sub.add_argument("--hard-pool", type=Path, required=True)
    p_sub.add_argument("--std-pool", type=Path, required=True)
    p_sub.add_argument("--output", type=Path, required=True)
    p_sub.add_argument("--eval-files", type=Path, nargs="*", default=[])
    p_sub.add_argument("--hard-count", type=int, default=180)
    p_sub.add_argument("--std-count", type=int, default=60)
    p_sub.add_argument("--seed", type=int, default=42)

    p_i2 = sub.add_parser("select-iter2-subset", help="Sample focused subset across selected composite categories")
    p_i2.add_argument("--comp-pool", type=Path, required=True)
    p_i2.add_argument("--output", type=Path, required=True)
    p_i2.add_argument("--eval-files", type=Path, nargs="*", default=[])
    p_i2.add_argument("--prefixes", type=str, default="tcomp-01,tcomp-03,tcomp-04,tcomp-06")
    p_i2.add_argument("--per-cat", type=int, default=36)
    p_i2.add_argument("--seed", type=int, default=52)

    p_mrg = sub.add_parser("merge-rollouts", help="Union iter1 non-dropped rollouts with iter2 and optional iter3")
    p_mrg.add_argument("--iter1", type=Path, required=True)
    p_mrg.add_argument("--iter2", type=Path, required=True)
    p_mrg.add_argument("--iter3", type=Path, default=None)
    p_mrg.add_argument("--output", type=Path, required=True)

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
            max_per_category=args.max_per_category,
        )
        print("Offline GRPO build complete:", info)
    elif args.cmd == "build-wc-input":
        info = build_wc_input_jsonl(
            generations_jsonl=args.generations,
            output_jsonl=args.output,
            keep_all=args.keep_all,
            require_positive=args.require_positive,
        )
        print("White Circle input build complete:", info)
    elif args.cmd == "select-rollout-subset":
        info = select_rollout_subset(
            hard_pool_jsonl=args.hard_pool,
            std_pool_jsonl=args.std_pool,
            output_jsonl=args.output,
            eval_files=args.eval_files,
            hard_count=args.hard_count,
            std_count=args.std_count,
            seed=args.seed,
        )
        print("Rollout subset selected:", info)
    elif args.cmd == "select-iter2-subset":
        prefixes = tuple(p.strip() for p in args.prefixes.split(",") if p.strip())
        info = select_iter2_subset(
            comp_pool_jsonl=args.comp_pool,
            output_jsonl=args.output,
            eval_files=args.eval_files,
            per_cat=args.per_cat,
            seed=args.seed,
            prefixes=prefixes,
        )
        print("Iter2/3 rollout subset selected:", info)
    elif args.cmd == "merge-rollouts":
        info = merge_rollouts(
            iter1_jsonl=args.iter1,
            iter2_jsonl=args.iter2,
            output_jsonl=args.output,
            iter3_jsonl=args.iter3,
        )
        print("Rollouts merged:", info)


if __name__ == "__main__":
    main()
