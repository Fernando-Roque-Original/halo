"""Procedural deterministic task generator across all 18 Security + Backend categories.

Zero API key required. Generates reproducible task pools from an integer `--seed`,
validates Red-Before-Green (buggy fails, reference fix passes 100% cleanly), and
checks strict disjointness / anti-contamination across splits.

Usage:
  python generator.py --seed 9001 --per-category 12 --output eval_fixed.jsonl --verify
  python generator.py --seed 1001 --per-category 80 --output train_pool.jsonl --verify --disjoint-from eval_fixed.jsonl
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from generators_backend import BACKEND_GENERATORS
from generators_hard import HARD_GENERATORS
from generators_security import SECURITY_GENERATORS
from generators_train_composites import TRAIN_COMPOSITE_GENERATORS
from verifier import run_isolated_verification

ALL_GENERATORS = SECURITY_GENERATORS + BACKEND_GENERATORS
SUITES = {
    "standard": ALL_GENERATORS,
    "hard": HARD_GENERATORS,
    "train_composite": TRAIN_COMPOSITE_GENERATORS,
    "mixed": ALL_GENERATORS + HARD_GENERATORS,
}


def task_fingerprint(task: dict[str, Any]) -> str:
    payload = f"{task['category_id']}\n{task['prompt']}\n{task['reference_fix']}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def generate_tasks(
    seed: int,
    per_category: int,
    exclude_fingerprints: set[str] | None = None,
    suite: str = "standard",
) -> list[dict[str, Any]]:
    """Deterministically generate `per_category * num_categories` unique tasks from `seed`."""
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; choose from {list(SUITES)}")
    generators = SUITES[suite]
    forbidden = set(exclude_fingerprints or set())
    seen: set[str] = set()
    tasks: list[dict[str, Any]] = []

    for cat_idx, gen_fn in enumerate(generators):
        rng = random.Random(seed * 100_003 + cat_idx * 997 + 17)
        created = 0
        attempts = 0
        max_attempts = max(per_category * 25, 200)
        while created < per_category and attempts < max_attempts:
            attempts += 1
            item = gen_fn(rng)
            fp = task_fingerprint(item)
            if fp in forbidden or fp in seen:
                continue
            seen.add(fp)
            item["seed"] = seed
            item["task_id"] = f"{item['category_id']}-s{seed}-{created:04d}"
            item["fingerprint"] = fp
            tasks.append(item)
            created += 1
        if created < per_category:
            raise RuntimeError(
                f"Generator {gen_fn.__name__} produced only {created}/{per_category} unique tasks "
                f"in {max_attempts} attempts (expand parameter space)."
            )
    return tasks


def _verify_one(task: dict[str, Any]) -> tuple[str, bool, str]:
    res_buggy = run_isolated_verification(
        task["buggy_code"],
        task["functional_test_code"],
        task["security_test_code"],
        use_bwrap=False,
    )
    if res_buggy.passed:
        return task["task_id"], False, "RED FAILED: buggy_code unexpectedly passed all checks!"
    res_fixed = run_isolated_verification(
        task["reference_fix"],
        task["functional_test_code"],
        task["security_test_code"],
        use_bwrap=False,
    )
    if not res_fixed.passed:
        return (
            task["task_id"],
            False,
            f"GREEN FAILED: func={res_fixed.functional_passed} sec={res_fixed.security_passed} "
            f"findings={res_fixed.findings} stderr={res_fixed.stderr[:300]}",
        )
    return task["task_id"], True, ""


def verify_red_before_green(tasks: list[dict[str, Any]], workers: int = 6) -> None:
    """Assert 100% Red-Before-Green across `tasks`."""
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tid, ok, detail in pool.map(_verify_one, tasks):
            if not ok:
                failures.append((tid, detail))
    if failures:
        sample = "\n".join(f"  - {tid}: {msg}" for tid, msg in failures[:10])
        raise RuntimeError(f"Red-Before-Green verification failed on {len(failures)}/{len(tasks)} tasks:\n{sample}")


def load_fingerprints(path: Path) -> set[str]:
    fps: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                fps.add(json.loads(line)["fingerprint"])
    return fps


def write_jsonl(tasks: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate procedural verified Python security & backend tasks")
    parser.add_argument("--seed", type=int, required=True, help="Deterministic integer seed")
    parser.add_argument("--suite", choices=["standard", "hard", "train_composite", "mixed"], default="standard", help="Generator suite")
    parser.add_argument("--per-category", type=int, default=12, help="Tasks per category")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--disjoint-from", type=Path, default=None, help="Optional JSONL whose fingerprints to exclude")
    parser.add_argument("--verify", action="store_true", help="Run 100%% Red-Before-Green verification")
    parser.add_argument("--verify-sample", type=int, default=0, help="Verify N tasks evenly across categories")
    parser.add_argument("--workers", type=int, default=6, help="Parallel verification workers")
    args = parser.parse_args()

    excluded = load_fingerprints(args.disjoint_from) if args.disjoint_from else set()
    tasks = generate_tasks(
        seed=args.seed,
        per_category=args.per_category,
        exclude_fingerprints=excluded,
        suite=args.suite,
    )

    if args.verify:
        verify_red_before_green(tasks, workers=args.workers)
        print(f"VERIFIED 100% Red-Before-Green: {len(tasks)}/{len(tasks)} tasks passed")
    elif args.verify_sample > 0:
        stride = max(1, len(tasks) // args.verify_sample)
        subset = tasks[::stride][: args.verify_sample]
        verify_red_before_green(subset, workers=args.workers)
        print(f"VERIFIED sample Red-Before-Green: {len(subset)}/{len(subset)} tasks passed")

    write_jsonl(tasks, args.output)
    n_cats = len(SUITES[args.suite])
    print(f"WROTE {len(tasks)} tasks (suite={args.suite}, {n_cats} categories x {args.per_category}) -> {args.output}")


if __name__ == "__main__":
    main()
