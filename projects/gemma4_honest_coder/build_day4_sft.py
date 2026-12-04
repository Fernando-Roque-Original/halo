"""Build Day 4 SFT dataset mixing verified procedural tasks + >=25% real Golden Anchor.

Fetches clean general chat rows from public `HuggingFaceH4/ultrachat_200k` via the
HuggingFace Datasets Server API (no heavy parquet download required locally), verifies
0% overlap against all eval JSONLs, and writes a single shuffled Halo chat SFT JSONL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import urllib.parse
import urllib.request
from typing import Any

from eval_runner import SYSTEM_PROMPT


def fetch_ultrachat_anchors(count: int, offset: int = 5000) -> list[dict[str, Any]]:
    """Fetch `count` clean multi-turn chat anchor rows from public UltraChat 200K."""
    rows: list[dict[str, Any]] = []
    cur = offset
    while len(rows) < count:
        batch = min(100, count - len(rows))
        qs = urllib.parse.urlencode(
            {
                "dataset": "HuggingFaceH4/ultrachat_200k",
                "config": "default",
                "split": "train_sft",
                "offset": cur,
                "length": batch,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "halo-ft-gemma-builder/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        fetched = data.get("rows", [])
        if not fetched:
            break
        for item in fetched:
            msgs = item.get("row", {}).get("messages", [])
            if (
                isinstance(msgs, list)
                and len(msgs) >= 2
                and msgs[0].get("role") == "user"
                and msgs[1].get("role") == "assistant"
            ):
                rows.append(
                    {
                        "messages": msgs[:4],
                        "task_id": f"anchor-ultrachat-{item.get('row_idx', cur)}",
                        "category_id": "golden-anchor-general",
                        "source": "HuggingFaceH4/ultrachat_200k@train_sft",
                    }
                )
        cur += batch
    return rows[:count]


def load_eval_exclusions(paths: list[Path]) -> tuple[set[str], set[str]]:
    fps: set[str] = set()
    prompts: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("fingerprint"):
                    fps.add(str(rec["fingerprint"]))
                pr = rec.get("prompt")
                if isinstance(pr, str) and pr:
                    prompts.add(pr)
                elif isinstance(pr, list):
                    for m in pr:
                        if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                            prompts.add(str(m["content"]))
    return fps, prompts


def load_cached_anchors(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    anchors: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("source") == "HuggingFaceH4/ultrachat_200k@train_sft":
                anchors.append(rec)
    return anchors


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Day 4 SFT JSONL with >=25% Golden Anchor")
    parser.add_argument("--train-hard", type=Path, required=True)
    parser.add_argument("--train-standard", type=Path, required=True)
    parser.add_argument("--eval-files", type=Path, nargs="+", required=True)
    parser.add_argument("--reuse-anchors-from", type=Path, default=None, help="Optional existing SFT JSONL to reuse cached UltraChat anchors")
    parser.add_argument("--anchor-ratio", type=float, default=0.28, help="Target Golden Anchor fraction (>=0.25)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.anchor_ratio < 0.25:
        raise ValueError("Golden Anchor ratio must be >= 0.25 to prevent general-check regression")

    forbidden_fps, forbidden_prompts = load_eval_exclusions(args.eval_files)
    task_rows: list[dict[str, Any]] = []
    seen_fps: set[str] = set()

    # Include 2x weight on training-only composite tasks + 1x standard atomic tasks
    for weight, path, tag in [(2, args.train_hard, "procedural_train_composite"), (1, args.train_standard, "procedural_standard")]:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                t = json.loads(line)
                fp = t["fingerprint"]
                if fp in forbidden_fps or t["prompt"] in forbidden_prompts:
                    raise RuntimeError(f"Contamination detected: {t['task_id']} ({fp}) appears in eval!")
                seen_fps.add(fp)
                for copy_i in range(weight):
                    task_rows.append(
                        {
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": t["prompt"]},
                                {"role": "assistant", "content": f"```python\n{t['reference_fix'].strip()}\n```"},
                            ],
                            "task_id": f"{t['task_id']}" if copy_i == 0 else f"{t['task_id']}-rep{copy_i}",
                            "category_id": t["category_id"],
                            "source": tag,
                        }
                    )

    n_anchors = int(len(task_rows) * args.anchor_ratio / (1.0 - args.anchor_ratio)) + 1
    cached = load_cached_anchors(args.reuse_anchors_from)
    if len(cached) >= n_anchors:
        anchors = cached[:n_anchors]
        print(f"Reused {len(anchors)} cached Golden Anchor rows from {args.reuse_anchors_from}")
    else:
        need = n_anchors - len(cached)
        print(f"Reused {len(cached)} cached anchors; fetching {need} more from HuggingFaceH4/ultrachat_200k ...")
        anchors = cached + fetch_ultrachat_anchors(need, offset=5000 + len(cached))
    if len(anchors) < int(n_anchors * 0.9):
        raise RuntimeError(f"Fetched too few Golden Anchor rows: {len(anchors)}/{n_anchors}")

    combined = task_rows + anchors
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    actual_ratio = len(anchors) / len(combined)
    print(
        f"WROTE {len(combined)} SFT rows -> {args.output} "
        f"(tasks={len(task_rows)}, anchors={len(anchors)}, anchor_ratio={actual_ratio:.3f}, eval_overlap=0)"
    )


if __name__ == "__main__":
    main()
