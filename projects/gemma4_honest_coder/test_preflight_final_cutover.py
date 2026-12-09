"""Isolated unit tests for preflight_final_cutover.py."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import preflight_final_cutover as pfc
import pytest
import yaml

LOVABLE_ROOT = pfc.EXPECTED_PARTNER_URL
LOVABLE_WRITEUP = pfc.EXPECTED_LOVABLE_WRITEUP_URL
HF_SPACE_WRITEUP = "https://huggingface.co/spaces/honest-coder-team/gemma4-honest-coder-arena"


def _base_submission(*, final_review: bool = False, post: str = "") -> dict[str, Any]:
    """Return a minimal valid submission.yaml mapping matching competition rules."""
    return {
        "schema": 1,
        "track": "ft-gemma",
        "partner_tracks": [
            "white-circle",
            "modal",
            "baseten",
            "nebius",
            "openrouter",
            "firecrawl",
            "lovable",
        ],
        "title": "The RLVR Security Trap",
        "description": (
            "Champion v8 ckpt-24 improves clean_pass_rate from 72.57% to 75.35% (+2.78 pp, N=288, "
            "1,280 live WC rollouts, lr=2e-6, consensus 0.907)."
        ),
        "base_commit": pfc.EXPECTED_BASE_COMMIT,
        "run": {
            "command": "halo launch grpo/offline config.yaml -n 1 -- --report_to=none",
            "config": "projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v8_hub.yaml",
            "gpus": 1,
            "hardware": "H200",
            "minutes": 8,
        },
        "result": {
            "metric": "clean_pass_rate",
            "unit": "%",
            "baseline": 72.57,
            "value": 75.35,
            "repeats": 3,
            "seed": 42,
            "conditions": "seeds 42,43,44",
            "points": [
                {"label": "eval_hard_v2 clean_pass_rate", "baseline": 72.57, "value": 75.35},
                {"label": "BaxBench Modal HTTP sec_pass_rate", "baseline": 54.17, "value": 50.0},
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
            "checkpoint": "honest-coder-team/gemma4-honest-coder-v8-ckpt24",
            "recipe": "projects/gemma4_honest_coder/configs/offline_grpo_sandbox_wc_v8_hub.yaml",
            "command": "halo launch grpo/offline config.yaml -n 1 -- --report_to=none",
            "dataset": "honest-coder-team/gemma4-honest-coder-dataset",
            "dataset_code": "projects/gemma4_honest_coder/generators_train_composites.py",
            "generated_with": ["huggingface-jobs: google/gemma-4-26B-A4B-it"],
            "eval_command": "python eval_runner.py --seeds 42,43,44",
            "eval_data": "honest-coder-team/gemma4-honest-coder-eval",
            "post": post,
        },
        "partner": {
            "used": "White Circle, Modal, Baseten, Nebius, OpenRouter, Firecrawl, Lovable.",
            "url": LOVABLE_ROOT,
            "video": "",
        },
        "final_review": final_review,
        "trajectories": ["https://huggingface.co/datasets/honest-coder-team/gemma4-honest-coder-trajectories"],
        "builds_on": [
            "https://huggingface.co/google/gemma-4-26B-A4B-it (Apache-2.0)",
            "https://huggingface.co/datasets/LogicStar/BaxBench (MIT)",
        ],
        "writeup": HF_SPACE_WRITEUP,
        "artifacts": ["projects/gemma4_honest_coder/results/sample_result.json"],
        "agents": [{"name": "Claude Code", "model": "claude-opus-4-6"}],
        "notes": "Staging ready.",
        "limitations": "Small-N variance.",
        "extra": {"model": "google/gemma-4-26B-A4B-it"},
    }


def _base_submission_md() -> str:
    """Return a clean SUBMISSION.md whose numbers all appear in _base_submission()."""
    return (
        "# Submission\n\n"
        "<!-- Comment with 99999 should be ignored -->\n"
        "- Track: ft-gemma\n"
        "- Team lead: @Fernando-Roque-Original\n\n"
        "## Result\n\n"
        "Champion `v8 ckpt-24` raised `clean_pass_rate` from `72.57%` to `75.35%` (`+2.78 pp`, "
        "`N=288`, `3` seeds `42,43,44`, `1` H200, `8` minutes, `1280` WC rollouts, `lr=2e-6`, "
        "Modal HTTP `50.00%` vs `54.17%`, consensus `0.9070`).\n\n"
        "## Acknowledgment\n\n"
        "- Rules read and accepted by: @Fernando-Roque-Original, 2026-12-01\n"
    )


def _base_writeup_md() -> str:
    """Return a clean WRITEUP.md satisfying all Section 6 & Section 7 checks."""
    return (
        "# The RLVR Security Trap\n\n"
        "- **Team lead:** `@Fernando-Roque-Original`\n\n"
        "## 6. Third-Party Materials\n\n"
        "| Asset | Source / Author | License / Terms | How Used |\n"
        "|---|---|---|---|\n"
        "| `google/gemma-4-26B-A4B-it` | Google | Apache-2.0 | Base MoE model. |\n\n"
        "## 7. Platforms Used\n\n"
        "| Platform | Partner Track | What Ran There |\n"
        "|---|---|---|\n"
        f"| **Lovable** | `lovable` | Public dashboard at {LOVABLE_ROOT}. |\n"
    )


def _create_fixture_repo(
    tmp_path: Path,
    *,
    submission: dict[str, Any] | None = None,
    submission_md: str | None = None,
    writeup_md: str | None = None,
) -> Path:
    """Populate a self-contained synthetic repo directory under tmp_path."""
    repo = tmp_path / "repo"
    (repo / "competition").mkdir(parents=True)
    (repo / "projects" / "gemma4_honest_coder" / "results").mkdir(parents=True)
    (repo / "projects" / "gemma4_honest_coder" / "writeup").mkdir(parents=True)

    sub_data = _base_submission() if submission is None else submission
    (repo / "competition" / "submission.yaml").write_text(
        yaml.safe_dump(sub_data, sort_keys=False),
        encoding="utf-8",
    )
    (repo / "competition" / "SUBMISSION.md").write_text(
        _base_submission_md() if submission_md is None else submission_md,
        encoding="utf-8",
    )
    (repo / "projects" / "gemma4_honest_coder" / "writeup" / "WRITEUP.md").write_text(
        _base_writeup_md() if writeup_md is None else writeup_md,
        encoding="utf-8",
    )
    (repo / "projects" / "gemma4_honest_coder" / "generators_train_composites.py").write_text(
        '"""Synthetic generator fixture."""\n',
        encoding="utf-8",
    )
    (repo / "projects" / "gemma4_honest_coder" / "results" / "sample_result.json").write_text(
        '{"ok": true}\n',
        encoding="utf-8",
    )
    return repo


def _result_map(results: list[pfc.CheckResult]) -> dict[str, pfc.CheckResult]:
    """Index CheckResult items by check name."""
    return {r.name: r for r in results}


def test_private_staging_offline_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI exits 0 in --mode private-staging --offline on a clean fixture repo."""
    repo = _create_fixture_repo(tmp_path)
    exit_code = pfc.main(["--mode", "private-staging", "--offline", "--repo-root", str(repo)])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Summary: PASS" in out
    assert "[PASS] base_commit:" in out
    assert "[PASS] submission_number_parity:" in out
    assert "[PASS] writeup_gemma4_license:" in out
    assert "[PASS] hygiene_scan:" in out
    assert "[PASS] gate_final_review:" in out


def test_secret_and_hygiene_detection_fail(tmp_path: Path) -> None:
    """Hygiene scanner catches leaked tokens, local paths, placeholders, and private repo names."""
    repo = _create_fixture_repo(tmp_path)
    leaked_file = repo / "projects" / "gemma4_honest_coder" / "leaked_fixture.py"
    # Build synthetic tokens via concatenation so this test file itself holds no literal secrets.
    fake_hf = "hf_" + "AbCdEfGhIjKlMnOpQrSt1234"
    fake_sk = "sk-" + "proj-1234567890abcdef1234"
    fake_ghp = "ghp_" + "1234567890abcdefABCD"
    fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    fake_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
    fake_path = "/home/" + "aulo/secret"
    fake_priv = "https://github.com/example/halo-" + "private.git"
    fake_todo = "T" + "ODO: remove before cutover"
    leaked_file.write_text(
        "\n".join([fake_hf, fake_sk, fake_ghp, fake_aws, fake_pem, fake_path, fake_priv, fake_todo]) + "\n",
        encoding="utf-8",
    )

    results = _result_map(pfc.run_preflight(repo, mode="private-staging", offline=True))
    assert results["hygiene_scan"].status == "FAIL"
    detail = results["hygiene_scan"].detail
    assert "secret:hf_token" in detail
    assert "secret:sk_token" in detail
    assert "secret:ghp_token" in detail
    assert "secret:aws_access_key" in detail
    assert "secret:private_key" in detail
    assert "local_path:home_aulo" in detail
    assert "private_repo:halo_private" in detail
    assert "placeholder:todo" in detail
    assert fake_hf not in detail


def test_public_cutover_fails_when_final_review_is_false(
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


def test_submission_md_number_parity_pass_and_fail(tmp_path: Path) -> None:
    """SUBMISSION.md number parity passes when all numbers match and fails on unbacked numbers."""
    repo_ok = _create_fixture_repo(tmp_path / "ok")
    ok_results = _result_map(pfc.run_preflight(repo_ok, mode="private-staging", offline=True))
    assert ok_results["submission_number_parity"].status == "PASS"

    bad_md = _base_submission_md() + "\nUnverified bonus metric: `98.76%` across `404` trials.\n"
    repo_bad = _create_fixture_repo(tmp_path / "bad", submission_md=bad_md)
    bad_results = _result_map(pfc.run_preflight(repo_bad, mode="private-staging", offline=True))
    assert bad_results["submission_number_parity"].status == "FAIL"
    assert "98.76" in bad_results["submission_number_parity"].detail
    assert "404" in bad_results["submission_number_parity"].detail


def test_live_writeup_lovable_warning_in_private_staging_vs_fail_in_public_cutover(
    tmp_path: Path,
) -> None:
    """Stale live Lovable /writeup (even with Lovable hosting badge) warns in staging and fails in cutover."""
    stale_lovable_html = (
        "<html><head><title>Writeup &amp; Platforms Used</title></head>"
        "<body><article><h2>7. Platforms Used</h2>"
        "<p>White Circle, Modal, Baseten, Nebius, OpenRouter, Firecrawl.</p>"
        "</article>"
        '<aside id="lovable-badge" aria-label="Edit with Lovable">'
        '<a href="https://lovable.dev/projects/example">Edit with Lovable</a></aside>'
        "</body></html>"
    )
    updated_writeup_html = (
        "<html><body><article><h2>7. Platforms Used</h2>"
        "<p>White Circle, Modal, Baseten, Nebius, OpenRouter, Firecrawl, Lovable.</p>"
        "</article></body></html>"
    )

    def stale_fetcher(url: str) -> pfc.HttpResponse:
        if url == LOVABLE_WRITEUP:
            return pfc.HttpResponse(status=200, body=stale_lovable_html)
        if url == HF_SPACE_WRITEUP:
            return pfc.HttpResponse(status=200, body=updated_writeup_html)
        return pfc.HttpResponse(status=200, body="<html>ok</html>")

    staging_repo = _create_fixture_repo(tmp_path / "staging", submission=_base_submission(final_review=False))
    staging_results = pfc.run_preflight(staging_repo, mode="private-staging", offline=False, fetcher=stale_fetcher)
    staging_map = _result_map(staging_results)
    assert staging_map["live_lovable_writeup"].status == "WARN"
    assert all(r.status != "FAIL" for r in staging_results)
    report = pfc.format_report(staging_results, "private-staging", False, staging_repo)
    assert "[WARN:PRE-CUTOVER] live_lovable_writeup:" in report
    assert "Summary: PASS" in report

    cutover_sub = _base_submission(
        final_review=True,
        post="https://x.com/FernandoRoque/status/1234567890",
    )
    cutover_repo = _create_fixture_repo(tmp_path / "cutover", submission=cutover_sub)
    cutover_fail = _result_map(
        pfc.run_preflight(cutover_repo, mode="public-cutover", offline=False, fetcher=stale_fetcher)
    )
    assert cutover_fail["live_lovable_writeup"].status == "FAIL"
    assert cutover_fail["live_hf_writeup"].status == "PASS"
    assert cutover_fail["live_hf_hub_urls"].status == "PASS"

    def fresh_fetcher(url: str) -> pfc.HttpResponse:
        if url in (LOVABLE_WRITEUP, HF_SPACE_WRITEUP):
            return pfc.HttpResponse(status=200, body=updated_writeup_html)
        return pfc.HttpResponse(status=200, body="<html>ok</html>")

    cutover_pass = pfc.run_preflight(cutover_repo, mode="public-cutover", offline=False, fetcher=fresh_fetcher)
    assert all(r.status != "FAIL" for r in cutover_pass)
    assert _result_map(cutover_pass)["live_lovable_writeup"].status == "PASS"
    assert _result_map(cutover_pass)["live_hf_writeup"].status == "PASS"


def test_public_cutover_fails_on_private_hf_url_and_stale_hf_space(tmp_path: Path) -> None:
    """public-cutover fails when an HF Hub URL returns 401 or HF Space writeup omits Lovable."""
    cutover_sub = _base_submission(
        final_review=True,
        post="https://twitter.com/FernandoRoque/status/1234567890",
    )
    repo = _create_fixture_repo(tmp_path, submission=cutover_sub)

    def mixed_fetcher(url: str) -> pfc.HttpResponse:
        if "gemma4-honest-coder-v8-ckpt24" in url:
            return pfc.HttpResponse(status=401, body="Unauthorized", error="HTTP 401")
        if url == LOVABLE_WRITEUP:
            return pfc.HttpResponse(status=200, body="## 7. Platforms Used\nLovable")
        if url == HF_SPACE_WRITEUP:
            return pfc.HttpResponse(status=200, body="## 7. Platforms Used\nModal only")
        return pfc.HttpResponse(status=200, body="ok")

    results = _result_map(pfc.run_preflight(repo, mode="public-cutover", offline=False, fetcher=mixed_fetcher))
    assert results["live_hf_hub_urls"].status == "FAIL"
    assert "gemma4-honest-coder-v8-ckpt24" in results["live_hf_hub_urls"].detail
    assert results["live_hf_writeup"].status == "FAIL"
    assert results["live_lovable_writeup"].status == "PASS"


def test_schema_comparison_allows_extra_freeform_keys_and_rejects_unknown_keys() -> None:
    """compare_submission_schema permits arbitrary extra keys while catching unexpected keys elsewhere."""
    upstream = _base_submission()
    upstream["extra"] = {}
    upstream["result"]["baseline"] = None

    valid_cur = copy.deepcopy(upstream)
    valid_cur["extra"] = {"model": "google/gemma-4-26B-A4B-it", "custom_tag": "v8"}
    valid_cur["result"]["baseline"] = 72.57
    assert pfc.compare_submission_schema(upstream, valid_cur) == []

    bad_cur = copy.deepcopy(valid_cur)
    bad_cur["result"]["baseline"] = "72.57"
    bad_cur["bogus_field"] = True
    errors = pfc.compare_submission_schema(upstream, bad_cur)
    assert any("unexpected keys: bogus_field" in e for e in errors)
    assert any("result.baseline" in e for e in errors)


def test_writeup_md_validation_catches_missing_license_and_section7(tmp_path: Path) -> None:
    """WRITEUP.md validator fails when Gemma 4 license is not Apache-2.0 or Section 7 lacks Lovable."""
    bad_writeup = (
        "# Title\n"
        "- **Team lead:** `@Fernando-Roque-Original`\n"
        "## 6. Third-Party Materials\n"
        "| `google/gemma-4-26B-A4B-it` | Google | Gemma Terms of Use | Base |\n"
        "## 7. Platforms Used\n"
        "| Modal | modal | Training |\n"
    )
    repo = _create_fixture_repo(tmp_path, writeup_md=bad_writeup)
    results = _result_map(pfc.run_preflight(repo, mode="private-staging", offline=True))
    assert results["writeup_team_lead"].status == "PASS"
    assert results["writeup_gemma4_license"].status == "FAIL"
    assert results["writeup_platforms_used"].status == "FAIL"
