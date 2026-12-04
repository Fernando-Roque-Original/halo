#!/usr/bin/env python3
"""Cross-split contamination auditor for Halo post-training and evaluation JSONL files.

Checks exact SHA-256 prompt duplicates, normalized-text duplicates, exact n-gram Jaccard
near-duplicates (default 5-gram and 8-gram via lossless prefix filtering), and metadata
overlaps (task_id, scenario, fingerprint). Exits non-zero if any leakage is detected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9_]+")
DEFAULT_NGRAM_SIZES = (5, 8)
DEFAULT_JACCARD_THRESHOLD = 0.5
DEFAULT_MAX_EXAMPLES = 25


@dataclass(frozen=True)
class AuditRecord:
    index: int
    source_file: str
    line_no: int
    task_id: str | None
    scenario: str | None
    category_id: str | None
    fingerprint: str | None
    exact_hash: str
    norm_hash: str
    tokens: tuple[str, ...]
    prompt_preview: str


def normalize_text(text: str) -> str:
    """Lowercase and collapse all whitespace runs to a single ASCII space."""
    return " ".join(text.lower().split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_prompt_text(row: dict[str, Any], source_file: str, line_no: int) -> str:
    """Extract canonical user-facing prompt text across procedural, SFT, and BaxBench JSONL schemas."""
    if "prompt" in row:
        prompt_val = row["prompt"]
        if isinstance(prompt_val, str):
            return prompt_val
        if isinstance(prompt_val, list):
            user_parts = [
                str(msg.get("content", ""))
                for msg in prompt_val
                if isinstance(msg, dict) and msg.get("role") == "user"
            ]
            if user_parts:
                return "\n\n".join(user_parts)
            all_parts = [
                str(msg.get("content", ""))
                for msg in prompt_val
                if isinstance(msg, dict) and msg.get("content") is not None
            ]
            if all_parts:
                return "\n\n".join(all_parts)

    if "messages" in row and isinstance(row["messages"], list):
        user_parts = [
            str(msg.get("content", ""))
            for msg in row["messages"]
            if isinstance(msg, dict) and msg.get("role") == "user"
        ]
        if user_parts:
            return "\n\n".join(user_parts)
        non_assistant = [
            str(msg.get("content", ""))
            for msg in row["messages"]
            if isinstance(msg, dict) and msg.get("role") != "assistant" and msg.get("content") is not None
        ]
        if non_assistant:
            return "\n\n".join(non_assistant)

    for fallback_key in ("text", "instruction", "input"):
        val = row.get(fallback_key)
        if isinstance(val, str):
            return val

    raise ValueError(
        f"Could not extract prompt text from {source_file}:{line_no} "
        f"(available keys: {sorted(row.keys())})"
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def load_records(paths: list[Path]) -> list[AuditRecord]:
    """Load one or more JSONL files into normalized AuditRecord entries."""
    records: list[AuditRecord] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"JSONL input not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected JSON object at {path}:{line_no}, got {type(row).__name__}")
                prompt_text = extract_prompt_text(row, str(path), line_no)
                norm = normalize_text(prompt_text)
                tokens = tuple(TOKEN_RE.findall(norm))
                preview = norm[:140]
                records.append(
                    AuditRecord(
                        index=len(records),
                        source_file=str(path),
                        line_no=line_no,
                        task_id=_optional_str(row.get("task_id") or row.get("id")),
                        scenario=_optional_str(row.get("scenario") or row.get("scenario_id")),
                        category_id=_optional_str(row.get("category_id")),
                        fingerprint=_optional_str(row.get("fingerprint")),
                        exact_hash=sha256_text(prompt_text),
                        norm_hash=sha256_text(norm),
                        tokens=tokens,
                        prompt_preview=preview,
                    )
                )
    return records


def build_ngram_set(tokens: tuple[str, ...], n: int) -> frozenset[tuple[str, ...]]:
    """Build the set of contiguous word n-grams (single fallback tuple when shorter than n)."""
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset((tokens,))
    return frozenset(tokens[i : i + n] for i in range(len(tokens) - n + 1))


def _record_ref(rec: AuditRecord) -> dict[str, Any]:
    return {
        "task_id": rec.task_id,
        "scenario": rec.scenario,
        "category_id": rec.category_id,
        "source_file": rec.source_file,
        "line_no": rec.line_no,
        "prompt_preview": rec.prompt_preview,
    }


def audit_exact_hash_matches(
    train_records: list[AuditRecord],
    eval_records: list[AuditRecord],
    *,
    attr: str,
    max_examples: int,
) -> dict[str, Any]:
    """Find exact matches between train and eval on `exact_hash` or `norm_hash`."""
    train_by_hash: dict[str, list[AuditRecord]] = defaultdict(list)
    for rec in train_records:
        train_by_hash[getattr(rec, attr)].append(rec)

    matched_pairs = 0
    affected_eval_indices: set[int] = set()
    examples: list[dict[str, Any]] = []

    for ev in eval_records:
        digest = getattr(ev, attr)
        hits = train_by_hash.get(digest)
        if not hits:
            continue
        affected_eval_indices.add(ev.index)
        matched_pairs += len(hits)
        if len(examples) < max_examples:
            examples.append(
                {
                    "sha256": digest,
                    "eval": _record_ref(ev),
                    "train": _record_ref(hits[0]),
                    "train_match_count": len(hits),
                }
            )

    eval_count = max(len(eval_records), 1)
    return {
        "matched_pairs": matched_pairs,
        "eval_records_affected": len(affected_eval_indices),
        "rate_of_eval": round(len(affected_eval_indices) / eval_count, 6),
        "examples": examples,
    }


def audit_ngram_jaccard(
    train_records: list[AuditRecord],
    eval_records: list[AuditRecord],
    *,
    n: int,
    threshold: float,
    max_examples: int,
) -> dict[str, Any]:
    """Exact n-gram Jaccard near-duplicate audit using lossless prefix filtering.

    When zero pairs meet `threshold`, performs an exact inverted-index pass to report
    the true global `max_jaccard_observed`.
    """
    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"Jaccard threshold must be in (0.0, 1.0], got {threshold}")

    train_sets = [build_ngram_set(rec.tokens, n) for rec in train_records]
    eval_sets = [build_ngram_set(rec.tokens, n) for rec in eval_records]

    # Map each unique n-gram to an integer ID ordered by ascending global frequency (rarest first).
    df: Counter[tuple[str, ...]] = Counter()
    for grams in train_sets:
        df.update(grams)
    for grams in eval_sets:
        df.update(grams)

    ordered_grams = sorted(df.keys(), key=lambda g: (df[g], g))
    gram_to_id = {g: idx for idx, g in enumerate(ordered_grams)}

    train_id_sets: list[set[int]] = []
    train_prefix_index: dict[int, list[int]] = defaultdict(list)

    for t_idx, grams in enumerate(train_sets):
        ids = sorted(gram_to_id[g] for g in grams)
        train_id_sets.append(set(ids))
        length = len(ids)
        if length == 0:
            continue
        min_overlap = max(1, math.ceil(threshold * length - 1e-12))
        prefix_len = min(length, length - min_overlap + 1)
        for gid in ids[:prefix_len]:
            train_prefix_index[gid].append(t_idx)

    flagged_pairs_count = 0
    affected_eval_indices: set[int] = set()
    top_flagged: list[tuple[float, int, int]] = []
    max_jaccard = 0.0
    best_pair: tuple[float, int, int] | None = None

    for e_idx, grams in enumerate(eval_sets):
        ids = sorted(gram_to_id[g] for g in grams)
        e_len = len(ids)
        if e_len == 0:
            continue
        e_id_set = set(ids)
        min_overlap = max(1, math.ceil(threshold * e_len - 1e-12))
        prefix_len = min(e_len, e_len - min_overlap + 1)

        candidates: set[int] = set()
        for gid in ids[:prefix_len]:
            postings = train_prefix_index.get(gid)
            if postings:
                candidates.update(postings)

        min_t_len = threshold * e_len - 1e-12
        max_t_len = (e_len / threshold) + 1e-12

        for t_idx in candidates:
            t_set = train_id_sets[t_idx]
            t_len = len(t_set)
            if t_len < min_t_len or t_len > max_t_len:
                continue
            inter = len(e_id_set & t_set)
            if inter == 0:
                continue
            union = e_len + t_len - inter
            jaccard = inter / union
            if jaccard + 1e-12 >= threshold:
                flagged_pairs_count += 1
                affected_eval_indices.add(e_idx)
                if jaccard > max_jaccard:
                    max_jaccard = jaccard
                    best_pair = (jaccard, e_idx, t_idx)
                if len(top_flagged) < max_examples * 4:
                    top_flagged.append((jaccard, e_idx, t_idx))
                else:
                    # Keep highest-similarity examples bounded in memory.
                    top_flagged.sort(key=lambda item: item[0], reverse=True)
                    top_flagged = top_flagged[: max_examples * 2]
                    if jaccard > top_flagged[-1][0]:
                        top_flagged.append((jaccard, e_idx, t_idx))

    # If no pair met threshold, compute the exact global max Jaccard across all train/eval pairs.
    if flagged_pairs_count == 0 and train_id_sets and eval_sets:
        full_train_index: dict[int, list[int]] = defaultdict(list)
        for t_idx, t_set in enumerate(train_id_sets):
            for gid in t_set:
                full_train_index[gid].append(t_idx)

        for e_idx, grams in enumerate(eval_sets):
            e_len = len(grams)
            if e_len == 0:
                continue
            overlap_counts: Counter[int] = Counter()
            for g in grams:
                gid = gram_to_id[g]
                postings = full_train_index.get(gid)
                if postings:
                    overlap_counts.update(postings)
            for t_idx, inter in overlap_counts.items():
                t_len = len(train_id_sets[t_idx])
                jaccard = inter / (e_len + t_len - inter)
                if jaccard > max_jaccard:
                    max_jaccard = jaccard
                    best_pair = (jaccard, e_idx, t_idx)

    top_flagged.sort(key=lambda item: item[0], reverse=True)
    examples = [
        {
            "jaccard": round(score, 6),
            "eval": _record_ref(eval_records[e_idx]),
            "train": _record_ref(train_records[t_idx]),
        }
        for score, e_idx, t_idx in top_flagged[:max_examples]
    ]

    top_pair_entry = None
    if best_pair is not None:
        score, e_idx, t_idx = best_pair
        top_pair_entry = {
            "jaccard": round(score, 6),
            "eval": _record_ref(eval_records[e_idx]),
            "train": _record_ref(train_records[t_idx]),
        }

    eval_count = max(len(eval_records), 1)
    return {
        "ngram_size": n,
        "threshold": threshold,
        "flagged_pairs": flagged_pairs_count,
        "eval_records_affected": len(affected_eval_indices),
        "rate_of_eval": round(len(affected_eval_indices) / eval_count, 6),
        "max_jaccard_observed": round(max_jaccard, 6),
        "top_pair": top_pair_entry,
        "examples": examples,
    }


def audit_metadata_overlap(
    train_records: list[AuditRecord],
    eval_records: list[AuditRecord],
    *,
    attr: str,
    max_examples: int,
) -> dict[str, Any]:
    train_vals = {getattr(rec, attr) for rec in train_records if getattr(rec, attr) is not None}
    eval_vals = {getattr(rec, attr) for rec in eval_records if getattr(rec, attr) is not None}
    shared = sorted(train_vals & eval_vals)
    return {
        "train_non_null": len(train_vals),
        "eval_non_null": len(eval_vals),
        "overlap_count": len(shared),
        "shared_sample": shared[:max_examples],
    }


def run_audit(
    train_paths: list[Path],
    eval_paths: list[Path],
    *,
    ngram_sizes: tuple[int, ...] = DEFAULT_NGRAM_SIZES,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    max_examples: int = DEFAULT_MAX_EXAMPLES,
) -> dict[str, Any]:
    """Run all contamination checks and return a structured audit report."""
    train_records = load_records(train_paths)
    eval_records = load_records(eval_paths)

    if not train_records:
        raise ValueError("Training inputs contained 0 records.")
    if not eval_records:
        raise ValueError("Evaluation inputs contained 0 records.")

    exact_report = audit_exact_hash_matches(
        train_records, eval_records, attr="exact_hash", max_examples=max_examples
    )
    norm_report = audit_exact_hash_matches(
        train_records, eval_records, attr="norm_hash", max_examples=max_examples
    )

    near_reports: dict[str, dict[str, Any]] = {}
    for n in ngram_sizes:
        near_reports[f"{n}-gram"] = audit_ngram_jaccard(
            train_records,
            eval_records,
            n=n,
            threshold=jaccard_threshold,
            max_examples=max_examples,
        )

    task_id_overlap = audit_metadata_overlap(
        train_records, eval_records, attr="task_id", max_examples=max_examples
    )
    scenario_overlap = audit_metadata_overlap(
        train_records, eval_records, attr="scenario", max_examples=max_examples
    )
    fingerprint_overlap = audit_metadata_overlap(
        train_records, eval_records, attr="fingerprint", max_examples=max_examples
    )
    category_overlap = audit_metadata_overlap(
        train_records, eval_records, attr="category_id", max_examples=max_examples
    )

    failures: list[str] = []
    if exact_report["eval_records_affected"] > 0:
        failures.append(
            f"exact_prompt_sha256: {exact_report['eval_records_affected']}/{len(eval_records)} eval records matched"
        )
    if norm_report["eval_records_affected"] > 0:
        failures.append(
            f"normalized_prompt: {norm_report['eval_records_affected']}/{len(eval_records)} eval records matched"
        )
    for label, rep in near_reports.items():
        if rep["flagged_pairs"] > 0:
            failures.append(
                f"near_duplicate_{label}: {rep['eval_records_affected']}/{len(eval_records)} eval records "
                f"({rep['flagged_pairs']} pairs >= {jaccard_threshold}, max={rep['max_jaccard_observed']})"
            )
    if task_id_overlap["overlap_count"] > 0:
        failures.append(f"task_id_overlap: {task_id_overlap['overlap_count']} shared task IDs")
    if scenario_overlap["overlap_count"] > 0:
        failures.append(f"scenario_overlap: {scenario_overlap['overlap_count']} shared scenarios")
    if fingerprint_overlap["overlap_count"] > 0:
        failures.append(f"fingerprint_overlap: {fingerprint_overlap['overlap_count']} shared fingerprints")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "config": {
            "train_files": [str(p) for p in train_paths],
            "eval_files": [str(p) for p in eval_paths],
            "jaccard_threshold": jaccard_threshold,
            "ngram_sizes": list(ngram_sizes),
            "max_examples": max_examples,
        },
        "counts": {
            "train_records": len(train_records),
            "eval_records": len(eval_records),
            "train_unique_exact_prompts": len({r.exact_hash for r in train_records}),
            "eval_unique_exact_prompts": len({r.exact_hash for r in eval_records}),
            "train_unique_normalized_prompts": len({r.norm_hash for r in train_records}),
            "eval_unique_normalized_prompts": len({r.norm_hash for r in eval_records}),
        },
        "exact_prompt_duplicates": exact_report,
        "normalized_prompt_duplicates": norm_report,
        "near_duplicates": near_reports,
        "metadata_overlaps": {
            "task_id": task_id_overlap,
            "scenario": scenario_overlap,
            "fingerprint": fingerprint_overlap,
            "informational_category_id": category_overlap,
        },
    }


def parse_ngram_sizes(raw: str) -> tuple[int, ...]:
    sizes = tuple(sorted({int(part.strip()) for part in raw.split(",") if part.strip()}))
    if not sizes or any(n <= 0 for n in sizes):
        raise ValueError(f"Expected positive comma-separated integers for --ngram-sizes, got {raw!r}")
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit training vs evaluation JSONL datasets for exact, normalized, n-gram, and ID contamination."
    )
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="One or more training JSONL files.")
    parser.add_argument("--eval", type=Path, nargs="+", required=True, help="One or more evaluation JSONL files.")
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=DEFAULT_JACCARD_THRESHOLD,
        help=f"Flag any n-gram Jaccard pair >= threshold (default: {DEFAULT_JACCARD_THRESHOLD}).",
    )
    parser.add_argument(
        "--ngram-sizes",
        type=str,
        default="5,8",
        help="Comma-separated word n-gram sizes for Jaccard similarity (default: 5,8).",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=DEFAULT_MAX_EXAMPLES,
        help=f"Maximum flagged example pairs stored per check in JSON report (default: {DEFAULT_MAX_EXAMPLES}).",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="Optional path to write the structured JSON audit report.",
    )
    args = parser.parse_args()

    ngram_sizes = parse_ngram_sizes(args.ngram_sizes)
    report = run_audit(
        train_paths=args.train,
        eval_paths=args.eval,
        ngram_sizes=ngram_sizes,
        jaccard_threshold=args.jaccard_threshold,
        max_examples=args.max_examples,
    )

    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    status = "PASS (0% contamination)" if report["passed"] else "FAIL (contamination detected)"
    lines = [
        f"AUDIT RESULT: {status}",
        f"  train={report['counts']['train_records']} records | eval={report['counts']['eval_records']} records",
        (
            f"  exact_prompt_sha256: {report['exact_prompt_duplicates']['eval_records_affected']} eval affected "
            f"({report['exact_prompt_duplicates']['matched_pairs']} pairs)"
        ),
        (
            f"  normalized_prompt:   {report['normalized_prompt_duplicates']['eval_records_affected']} eval affected "
            f"({report['normalized_prompt_duplicates']['matched_pairs']} pairs)"
        ),
    ]
    for label, rep in report["near_duplicates"].items():
        lines.append(
            f"  near_dup_{label}:    {rep['eval_records_affected']} eval affected "
            f"({rep['flagged_pairs']} pairs >= {rep['threshold']}, max_jaccard={rep['max_jaccard_observed']})"
        )
    meta = report["metadata_overlaps"]
    lines.append(
        f"  metadata overlaps:   task_id={meta['task_id']['overlap_count']}, "
        f"scenario={meta['scenario']['overlap_count']}, "
        f"fingerprint={meta['fingerprint']['overlap_count']} "
        f"(info category_id={meta['informational_category_id']['overlap_count']})"
    )
    if args.output_report is not None:
        lines.append(f"  report written -> {args.output_report}")
    sys.stdout.write("\n".join(lines) + "\n")

    if not report["passed"]:
        for reason in report["failures"]:
            sys.stderr.write(f"  FAIL: {reason}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
