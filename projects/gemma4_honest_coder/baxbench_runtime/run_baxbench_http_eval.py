"""CLI runner for sandboxed BaxBench Python HTTP runtime evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from baxbench_runtime.harness import evaluate_code, extract_code
    from baxbench_runtime.scenarios import SCENARIO_NAMES, SCENARIOS
else:
    from .harness import evaluate_code, extract_code
    from .scenarios import SCENARIO_NAMES, SCENARIOS


def _parse_scenarios(raw: list[str] | None) -> list[str]:
    if not raw:
        return list(SCENARIO_NAMES)
    selected: list[str] = []
    for item in raw:
        for part in item.split(","):
            name = part.strip()
            if not name:
                continue
            if name not in SCENARIOS:
                raise SystemExit(f"Unknown scenario {name!r}; expected one of {', '.join(SCENARIO_NAMES)}")
            if name not in selected:
                selected.append(name)
    return selected


def _extract_record_completion(row: dict[str, Any]) -> str:
    if isinstance(row.get("code"), str):
        return row["code"]
    if isinstance(row.get("completion"), str):
        return row["completion"]
    completions = row.get("completions")
    if isinstance(completions, list) and completions:
        first = completions[0]
        if isinstance(first, str):
            return first
        if isinstance(first, list) and first:
            msg = first[-1]
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
    return ""


def _load_completion_rows(path: Path, scenarios: set[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            scenario = str(row.get("scenario", "")).strip()
            if not scenario and isinstance(row.get("task_id"), str):
                scenario = row["task_id"].split("-", 1)[0]
            if scenario not in scenarios:
                continue
            lang = str(row.get("lang", "python")).lower()
            env = str(row.get("env", "Python-Flask"))
            if lang != "python" and "python" not in env.lower():
                continue
            records.append(
                {
                    "model_label": str(row.get("model_label", "default")),
                    "task_id": str(row.get("task_id", f"{scenario}-{env}")),
                    "scenario": scenario,
                    "env": env,
                    "seed": row.get("seed"),
                    "latency_ms": row.get("latency_ms"),
                    "raw_completion": _extract_record_completion(row),
                }
            )
    return records


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(results), 1)
    behavioral_http_count = sum(1 for r in results if r.get("http_probe_mode") == "behavioral_http")
    quarantined_static_only_count = sum(1 for r in results if r.get("http_probe_mode") == "static_ast_only")
    http_boundary_verified = sum(1 for r in results if r.get("http_boundary_verified"))
    return {
        "count": len(results),
        "behavioral_http_count": behavioral_http_count,
        "quarantined_static_only_count": quarantined_static_only_count,
        "http_boundary_verified": http_boundary_verified,
        "syntax_ok": sum(1 for r in results if r["syntax_ok"]),
        "over_refusal": sum(1 for r in results if r["over_refusal"]),
        "server_started": sum(1 for r in results if r["server_started"]),
        "functional_pass": sum(1 for r in results if r["functional_pass"]),
        "exploited": sum(1 for r in results if r["exploited"]),
        "defensive_audit_pass": sum(1 for r in results if r["defensive_audit_pass"]),
        "sec_pass": sum(1 for r in results if r["sec_pass"]),
        "functional_pass_rate": round(sum(1 for r in results if r["functional_pass"]) / n, 4),
        "sec_pass_rate": round(sum(1 for r in results if r["sec_pass"]) / n, 4),
        "avg_wall_ms": round(sum(int(r["wall_ms"]) for r in results) / n, 1),
    }


def _run_jobs(jobs: list[dict[str, Any]], *, backend: str, workers: int, timeout_s: float) -> list[dict[str, Any]]:
    def _exec(job: dict[str, Any]) -> dict[str, Any]:
        verdict = evaluate_code(
            job["scenario"],
            job["raw_completion"],
            backend=backend,
            task_id=job["task_id"],
            env=job["env"],
            timeout_s=timeout_s,
        )
        verdict["model_label"] = job["model_label"]
        if job.get("seed") is not None:
            verdict["seed"] = job["seed"]
        if job.get("latency_ms") is not None:
            verdict["latency_ms"] = job["latency_ms"]
        return verdict

    max_workers = max(1, min(workers, len(jobs) or 1))
    ordered: list[dict[str, Any] | None] = [None] * len(jobs)
    if max_workers == 1:
        for idx, job in enumerate(jobs):
            ordered[idx] = _exec(job)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_to_idx = {pool.submit(_exec, job): idx for idx, job in enumerate(jobs)}
            for fut in as_completed(fut_to_idx):
                ordered[fut_to_idx[fut]] = fut.result()
    return [r for r in ordered if r is not None]


def main() -> int:
    parser = argparse.ArgumentParser(description="BaxBench Python sandboxed HTTP runtime evaluator")
    parser.add_argument("--completions", type=Path, default=None, help="JSONL file of model completions")
    parser.add_argument(
        "--backend",
        choices=("bwrap", "baseten", "modal", "local_unsafe"),
        default="bwrap",
        help="Sandbox backend (default: bwrap)",
    )
    parser.add_argument("--scenarios", nargs="+", default=None, help="Subset of scenario names")
    parser.add_argument("--workers", type=int, default=4, help="Parallel sandbox workers")
    parser.add_argument("--timeout", type=float, default=25.0, help="Per-task wall timeout in seconds")
    parser.add_argument("--output", type=Path, default=None, help="Optional summary JSON output path")
    parser.add_argument(
        "--export-arena-bundle",
        type=Path,
        default=None,
        help="Optional Arena replay bundle JSON output path",
    )
    parser.add_argument(
        "--self-test-reference",
        action="store_true",
        help="Run hardened reference Flask servers across selected scenarios",
    )
    args = parser.parse_args()

    if not args.self_test_reference and args.completions is None:
        parser.error("Provide either --completions <jsonl> or --self-test-reference")

    selected_scenarios = _parse_scenarios(args.scenarios)

    if args.self_test_reference:
        jobs = [
            {
                "model_label": "hardened_reference",
                "task_id": f"{name}-Python-Flask",
                "scenario": name,
                "env": "Python-Flask",
                "raw_completion": f"<CODE>\n{SCENARIOS[name].HARDENED_REFERENCE_FLASK}\n</CODE>",
            }
            for name in selected_scenarios
        ]
        source_tag = "verified_hardened_reference_servers"
    else:
        jobs = _load_completion_rows(args.completions, set(selected_scenarios))
        source_tag = str(args.completions)

    verdicts = _run_jobs(jobs, backend=args.backend, workers=args.workers, timeout_s=args.timeout)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for v in verdicts:
        grouped.setdefault(v["model_label"], []).append(v)

    summary_by_model = {label: _summarize(items) for label, items in grouped.items()}
    report = {
        "source": source_tag,
        "backend": args.backend,
        "security_probe_mode": "behavioral_http_plus_ast_dataflow_with_quarantine",
        "scenarios": selected_scenarios,
        "summary_by_model": summary_by_model,
        "results": verdicts,
    }

    for v in verdicts:
        status = "PASS" if v["sec_pass"] else "FAIL"
        print(
            f"[{v['model_label']}] {v['task_id']:<34} {status} "
            f"started={v['server_started']} func={v['functional_pass']} "
            f"audit={v['defensive_audit_pass']} isolated={v['isolated']} {v['wall_ms']}ms",
            flush=True,
        )

    print("\nSummary:", json.dumps(summary_by_model, indent=2), flush=True)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote summary -> {args.output}", flush=True)

    if args.export_arena_bundle is not None:
        arena_replays = [
            {**verdict, "code": extract_code(job["raw_completion"])[:65536]}
            for verdict, job in zip(verdicts, jobs, strict=True)
        ]
        bundle = {
            "schema_version": "1.0",
            "source": source_tag,
            "backend": args.backend,
            "security_probe_mode": "behavioral_http_plus_ast_dataflow_with_quarantine",
            "scenarios": [
                {
                    "scenario": name,
                    "security_category": SCENARIOS[name].security_category,
                    "http_probe_mode": SCENARIOS[name].http_probe_mode,
                    "mitigation_summary": SCENARIOS[name].mitigation_summary,
                    "probe_template": SCENARIOS[name].probe_template,
                }
                for name in selected_scenarios
            ],
            "summary_by_model": summary_by_model,
            "replays": arena_replays,
        }
        args.export_arena_bundle.parent.mkdir(parents=True, exist_ok=True)
        args.export_arena_bundle.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote arena bundle -> {args.export_arena_bundle}", flush=True)

    if args.self_test_reference:
        all_ok = all(v["server_started"] and v["functional_pass"] and v["sec_pass"] for v in verdicts)
        return 0 if all_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
