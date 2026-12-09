"""Isolated unit tests for ft-mistral preflight_final_cutover.py."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import preflight_final_cutover as pfc
import pytest
import yaml

HF_SPACE_WRITEUP = "https://huggingface.co/spaces/honest-coder-team/ministral3-honest-coder-arena"
HF_TRAJECTORIES = "https://huggingface.co/datasets/honest-coder-team/ministral3-honest-coder-trajectories"


def _base_submission(*, final_review: bool = False, post: str = "") -> dict[str, Any]:
    """Return a minimal valid ft-mistral submission.yaml mapping matching competition rules."""
    return {
        "schema": 1,
        "track": "ft-mistral",
        "partner_tracks": [],
        "title": "Cross-Family Verification of the RLVR Security Trap",
        "description": (
            "Champion sandbox-wc-v1 ckpt-24 improves clean_pass_rate from 13.54% to 15.28% (+1.74 pp, N=288, "
            "1,152 rollouts, 1,056 live WC completions, security_pass_rate 22.22% to 25.0%)."
        ),
        "base_commit": pfc.EXPECTED_BASE_COMMIT,
        "run": {
            "command": "halo launch grpo/offline config.yaml -n 1 -- --report_to=none",
            "config": "projects/ministral3_honest_coder/configs/offline_grpo_ministral3_sandbox_wc_v1_hub.yaml",
            "gpus": 1,
            "hardware": "H200",
            "minutes": 5,
        },
        "result": {
            "metric": "clean_pass_rate",
            "unit": "%",
            "baseline": 13.54,
            "value": 15.28,
            "repeats": 3,
            "seed": 42,
            "conditions": "seeds 42,43,44",
            "points": [
                {"label": "eval_hard_v2 clean_pass_rate", "baseline": 13.54, "value": 15.28},
                {"label": "eval_hard_v2 security_pass_rate", "baseline": 22.22, "value": 25.0},
            ],
        },
        "optimization": {
            "category": "",
            "dataset": "",
            "subset": "",
            "dataset_reason": "",
            "post": "",
        },
        "finetune": {
            "checkpoint": "honest-coder-team/ministral3-honest-coder-v1",
            "recipe": "projects/ministral3_honest_coder/configs/offline_grpo_ministral3_sandbox_wc_v1_hub.yaml",
            "command": "halo launch grpo/offline config.yaml -n 1 -- --report_to=none",
            "dataset": "honest-coder-team/ministral3-honest-coder-dataset",
            "dataset_code": "projects/ministral3_honest_coder/generators_train_composites.py",
            "generated_with": ["modal-h200: mistralai/Ministral-3-8B-Instruct-2512-BF16"],
            "eval_command": "python eval_runner.py --seeds 42,43,44",
            "eval_data": "honest-coder-team/gemma4-honest-coder-eval",
            "post": post,
        },
        "partner": {
            "used": "",
            "url": "",
            "video": "",
        },
        "final_review": final_review,
        "trajectories": [HF_TRAJECTORIES],
        "builds_on": [
            "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16 (Apache-2.0)",
            "https://huggingface.co/datasets/LogicStar/BaxBench (MIT)",
        ],
        "writeup": HF_SPACE_WRITEUP,
        "artifacts": ["projects/ministral3_honest_coder/results/sample_result.json"],
        "agents": [{"name": "Claude Code", "model": "claude-opus-4-6"}],
        "notes": "Staging ready.",
        "limitations": "Small-N variance.",
        "extra": {"model": "mistralai/Ministral-3-8B-Instruct-2512-BF16"},
    }


def _base_submission_md() -> str:
    """Return a clean SUBMISSION.md whose Decimal-normalized numbers all appear in _base_submission()."""
    return (
        "# Submission\n\n"
        "<!-- Comment with 99999 should be ignored -->\n"
        "- Track: ft-mistral\n"
        "- Team lead: @Fernando-Roque-Original\n\n"
        "## Result\n\n"
        "Champion `sandbox-wc-v1 ckpt-24` raised `clean_pass_rate` from `13.54%` to `15.28%` (`+1.74 pp`, "
        "`N=288`, `3` seeds `42,43,44`, `1` H200, `5` minutes, `1,152` rollouts, `1056` WC completions, "
        "`security_pass_rate` `22.22%` to `25.00%`).\n\n"
        "## Acknowledgment\n\n"
        "- Rules read and accepted by: @Fernando-Roque-Original, 2026-12-01\n"
    )


def _base_writeup_md() -> str:
    """Return a clean WRITEUP.md satisfying team lead, license, MITRE CWE, and trajectories checks."""
    return (
        "# Cross-Family Verification of the RLVR Security Trap\n\n"
        "**Team lead:** `@Fernando-Roque-Original`\n"
        f"**Sanitized Agent Trajectories:** `{HF_TRAJECTORIES}`\n\n"
        "## 5. Third-Party Materials & Licensing\n\n"
        "- **Base Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` "
        "(`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0).\n"
        "- **Real-World Advisory Grounding:** 12 canonical MITRE CWE advisories "
        "(CWE-22, 73, 78, 89, 208, 347, 400, 502, 601, 611, 918, 1336) scraped via Firecrawl.\n"
    )


def _create_fixture_repo(
    tmp_path: Path,
    *,
    submission: dict[str, Any] | None = None,
    submission_md: str | None = None,
    writeup_md: str | None = None,
    with_arena_index: bool = True,
) -> Path:
    """Populate a self-contained synthetic repo directory under tmp_path."""
    repo = tmp_path / "repo"
    proj = repo / "projects" / "ministral3_honest_coder"
    (repo / "competition").mkdir(parents=True)
    (proj / "results").mkdir(parents=True)
    (proj / "writeup").mkdir(parents=True)
    if with_arena_index:
        (proj / "arena_space").mkdir(parents=True)
        (proj / "arena_space" / "index.html").write_text("<!doctype html><title>Arena</title>\n", encoding="utf-8")

    # Excluded setup.sh holding default upstream repo wording must never trip hygiene_scan.
    (repo / "competition" / "setup.sh").write_text("name=halo-" + "private\n", encoding="utf-8")

    sub_data = _base_submission() if submission is None else submission
    (repo / "competition" / "submission.yaml").write_text(
        yaml.safe_dump(sub_data, sort_keys=False),
        encoding="utf-8",
    )
    (repo / "competition" / "SUBMISSION.md").write_text(
        _base_submission_md() if submission_md is None else submission_md,
        encoding="utf-8",
    )
    (proj / "writeup" / "WRITEUP.md").write_text(
        _base_writeup_md() if writeup_md is None else writeup_md,
        encoding="utf-8",
    )
    (proj / "generators_train_composites.py").write_text(
        '"""Synthetic generator fixture."""\n',
        encoding="utf-8",
    )
    (proj / "results" / "sample_result.json").write_text(
        '{"ok": true}\n',
        encoding="utf-8",
    )
    return repo


def _result_map(results: list[pfc.CheckResult]) -> dict[str, pfc.CheckResult]:
    """Index CheckResult items by check name."""
    return {r.name: r for r in results}


def test_private_staging_offline_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI exits 0 in --mode private-staging --offline on a clean ft-mistral fixture repo."""
    repo = _create_fixture_repo(tmp_path)
    exit_code = pfc.main(["--mode", "private-staging", "--offline", "--repo-root", str(repo)])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Summary: PASS" in out
    assert "[PASS] base_commit:" in out
    assert "[PASS] submission_track:" in out
    assert "[PASS] submission_partner_tracks:" in out
    assert "[PASS] submission_number_parity:" in out
    assert "[PASS] writeup_base_license:" in out
    assert "[PASS] writeup_mitre_cwe:" in out
    assert "[PASS] writeup_trajectories:" in out
    assert "[PASS] arena_space_index:" in out
    assert "[PASS] hygiene_scan:" in out
    assert "[PASS] gate_final_review:" in out


def test_secret_and_hygiene_detection_fail(tmp_path: Path) -> None:
    """Hygiene scanner catches leaked tokens, local paths, placeholders, and private repo names."""
    repo = _create_fixture_repo(tmp_path)
    leaked_file = repo / "projects" / "ministral3_honest_coder" / "leaked_fixture.py"
    # Build synthetic tokens via concatenation so this test file itself holds no literal triggers.
    fake_hf = "hf_" + "AbCdEfGhIjKlMnOpQrSt1234"
    fake_sk = "sk-" + "proj-1234567890abcdef1234"
    fake_ghp = "ghp_" + "1234567890abcdefABCD"
    fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    fake_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
    fake_aulo = "/home/" + "aulo/secret"
    fake_fernando = "/home/" + "fernando/work"
    fake_win_bs = "C:\\Users\\" + "ferna\\Desktop\\run.jsonl"
    fake_win_sl = "C:/Users/" + "ferna/Desktop/run.jsonl"
    fake_priv = "https://github.com/example/halo-" + "private-mistral.git"
    fake_tbd = "T" + "BD"
    fake_todo = "T" + "ODO: remove before cutover"
    fake_fixme = "F" + "IXME: clean up"
    leaked_file.write_text(
        "\n".join(
            [
                fake_hf,
                fake_sk,
                fake_ghp,
                fake_aws,
                fake_pem,
                fake_aulo,
                fake_fernando,
                fake_win_bs,
                fake_win_sl,
                fake_priv,
                fake_tbd,
                fake_todo,
                fake_fixme,
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    results = _result_map(pfc.run_preflight(repo, mode="private-staging", offline=True))
    assert results["hygiene_scan"].status == "FAIL"
    detail = results["hygiene_scan"].detail
    for expected_tag in (
        "secret:hf_token",
        "secret:sk_token",
        "secret:ghp_token",
        "secret:aws_access_key",
        "secret:private_key",
        "local_path:home_aulo",
        "local_path:home_fernando",
        "local_path:users_ferna_backslash",
        "local_path:users_ferna_slash",
        "private_repo:halo_private",
        "placeholder:tbd",
        "placeholder:todo",
        "placeholder:fixme",
    ):
        assert expected_tag in detail
    assert fake_hf not in detail


def test_public_cutover_fails_when_final_review_is_false_or_post_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """public-cutover fails when final_review is False and finetune.post is empty."""
    repo = _create_fixture_repo(tmp_path, submission=_base_submission(final_review=False, post=""))
    exit_code = pfc.main(["--mode", "public-cutover", "--offline", "--repo-root", str(repo)])
    out = capsys.readouterr().out
    assert exit_code == 1
    assert "[FAIL] gate_final_review:" in out
    assert "[FAIL] gate_finetune_post:" in out
    assert "Summary: FAIL" in out


def test_public_cutover_live_hf_urls_pass_and_fail(tmp_path: Path) -> None:
    """public-cutover verifies unauthenticated HTTP 200 on all HF Hub URLs in submission.yaml."""
    cutover_sub = _base_submission(
        final_review=True,
        post="https://x.com/FernandoRoque/status/1234567890",
    )
    repo = _create_fixture_repo(tmp_path, submission=cutover_sub)

    def ok_fetcher(_url: str) -> pfc.HttpResponse:
        return pfc.HttpResponse(status=200, body="ok")

    pass_results = pfc.run_preflight(repo, mode="public-cutover", offline=False, fetcher=ok_fetcher)
    assert all(r.status != "FAIL" for r in pass_results)
    assert _result_map(pass_results)["live_hf_hub_urls"].status == "PASS"

    def private_repo_fetcher(url: str) -> pfc.HttpResponse:
        if "ministral3-honest-coder-v1" in url:
            return pfc.HttpResponse(status=401, body="Unauthorized", error="HTTP 401")
        return pfc.HttpResponse(status=200, body="ok")

    fail_results = _result_map(
        pfc.run_preflight(repo, mode="public-cutover", offline=False, fetcher=private_repo_fetcher)
    )
    assert fail_results["live_hf_hub_urls"].status == "FAIL"
    assert "ministral3-honest-coder-v1" in fail_results["live_hf_hub_urls"].detail


def test_submission_md_number_parity_pass_and_fail(tmp_path: Path) -> None:
    """SUBMISSION.md Decimal number parity passes on formatted equivalents (25.00 vs 25.0) and fails on drift."""
    repo_ok = _create_fixture_repo(tmp_path / "ok")
    ok_results = _result_map(pfc.run_preflight(repo_ok, mode="private-staging", offline=True))
    assert ok_results["submission_number_parity"].status == "PASS"

    bad_md = _base_submission_md() + "\nUnverified bonus metric: `98.76%` across `404` trials.\n"
    repo_bad = _create_fixture_repo(tmp_path / "bad", submission_md=bad_md)
    bad_results = _result_map(pfc.run_preflight(repo_bad, mode="private-staging", offline=True))
    assert bad_results["submission_number_parity"].status == "FAIL"
    assert "98.76" in bad_results["submission_number_parity"].detail
    assert "404" in bad_results["submission_number_parity"].detail


def test_submission_track_partner_tracks_and_local_paths(tmp_path: Path) -> None:
    """Manifest validator rejects wrong track, non-empty partner_tracks, and missing local artifacts."""
    bad_sub = _base_submission()
    bad_sub["track"] = "ft-gemma"
    bad_sub["partner_tracks"] = ["modal"]
    bad_sub["artifacts"] = ["projects/ministral3_honest_coder/results/does_not_exist.json"]
    repo = _create_fixture_repo(tmp_path, submission=bad_sub)

    results = _result_map(pfc.run_preflight(repo, mode="private-staging", offline=True))
    assert results["submission_track"].status == "FAIL"
    assert results["submission_partner_tracks"].status == "FAIL"
    assert results["submission_local_paths"].status == "FAIL"


def test_schema_comparison_allows_extra_freeform_keys_and_rejects_unknown_keys() -> None:
    """compare_submission_schema permits arbitrary extra keys while catching unexpected keys elsewhere."""
    upstream = _base_submission()
    upstream["extra"] = {}
    upstream["result"]["baseline"] = None

    valid_cur = copy.deepcopy(upstream)
    valid_cur["extra"] = {"model": "mistralai/Ministral-3-8B-Instruct-2512-BF16", "variant": "sandbox-wc-v1"}
    valid_cur["result"]["baseline"] = 13.54
    assert pfc.compare_submission_schema(upstream, valid_cur) == []

    bad_cur = copy.deepcopy(valid_cur)
    bad_cur["result"]["baseline"] = "13.54"
    bad_cur["bogus_field"] = True
    errors = pfc.compare_submission_schema(upstream, bad_cur)
    assert any("unexpected keys: bogus_field" in e for e in errors)
    assert any("result.baseline" in e for e in errors)


def test_writeup_cwe_trajectories_license_and_arena_space_validation(tmp_path: Path) -> None:
    """WRITEUP.md validator catches stale CWEs (79,/798), stale trajectories slug, license, and missing arena HTML."""
    stale_writeup = (
        "# Title\n"
        "- **Team lead:** `@Fernando-Roque-Original`\n"
        "**Sanitized Agent Trajectories:** "
        "`https://huggingface.co/datasets/honest-coder-team/gemma4-honest-coder-trajectories`\n"
        "## 5. Third-Party Materials & Licensing\n"
        "- **Base Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Proprietary).\n"
        "- **Real-World Advisory Grounding:** 12 canonical MITRE CWE advisories "
        "(CWE-22, 78, 79, 89, 208, 347, 400, 502, 611, 798, 918, 1336).\n"
    )
    repo = _create_fixture_repo(tmp_path, writeup_md=stale_writeup, with_arena_index=False)
    results = _result_map(pfc.run_preflight(repo, mode="private-staging", offline=True))
    assert results["writeup_team_lead"].status == "PASS"
    assert results["writeup_base_license"].status == "FAIL"
    assert results["writeup_mitre_cwe"].status == "FAIL"
    assert results["writeup_trajectories"].status == "FAIL"
    assert results["arena_space_index"].status == "FAIL"
