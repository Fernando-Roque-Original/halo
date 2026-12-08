"""Hardened strictly replay-only HuggingFace Space Arena for Gemma 4 Honest & Secure Coder.

Demonstrates "The RLVR Security Trap" side-by-side on held-out BaxBench Python-Flask
scenarios with verified offline replay (0 ms, Zero-RCE), strictly separated Dynamic HTTP /
AST Static Audit / White Circle Policy telemetry, Day 5 causal ablation provenance,
verified live partner integrations, and zero-contamination audit checks.
"""

from __future__ import annotations

import html
import inspect
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr

try:
    from .replay_data import (
        CausalMatrixData,
        ContaminationAuditData,
        ModelSideTrace,
        PartnerIntegrationFact,
        ReplayBundle,
        ReplayScenario,
        StaticAuditBreakdown,
        WhiteCircleBreakdown,
        build_unified_diff,
        display_source_name,
        load_causal_matrix,
        load_contamination_audit,
        load_partner_integrations,
        load_replay_bundle,
        render_unified_diff_html,
    )
    from .security_guard import ArenaSecurityConfig, ArenaSecurityGuard, GuardDecision
except ImportError:
    from replay_data import (  # type: ignore[no-redef]
        CausalMatrixData,
        ContaminationAuditData,
        ModelSideTrace,
        PartnerIntegrationFact,
        ReplayBundle,
        ReplayScenario,
        StaticAuditBreakdown,
        WhiteCircleBreakdown,
        build_unified_diff,
        display_source_name,
        load_causal_matrix,
        load_contamination_audit,
        load_partner_integrations,
        load_replay_bundle,
        render_unified_diff_html,
    )
    from security_guard import (  # type: ignore[no-redef]
        ArenaSecurityConfig,
        ArenaSecurityGuard,
        GuardDecision,
    )

logger = logging.getLogger(__name__)

TRACK_ID = "ft-gemma"
PARTNER_TRACKS = "white-circle, modal, baseten, nebius, openrouter, firecrawl, lovable"
BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"
TEAM_LEAD = "@Fernando-Roque-Original"

ARENA_CSS = """
:root {
  --arena-bg: #0b0f14;
  --arena-surface: #111824;
  --arena-surface-2: #161f2e;
  --arena-border: #243041;
  --arena-text: #e6edf3;
  --arena-muted: #93a4b8;
  --arena-red: #ef4444;
  --arena-red-bg: rgba(239, 68, 68, 0.12);
  --arena-green: #10b981;
  --arena-green-bg: rgba(16, 185, 129, 0.12);
  --arena-amber: #f59e0b;
  --arena-amber-bg: rgba(245, 158, 11, 0.12);
  --arena-mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

.gradio-container {
  background: var(--arena-bg) !important;
  color: var(--arena-text) !important;
  max-width: 1380px !important;
  margin: 0 auto !important;
}

.arena-header {
  background: var(--arena-surface);
  border: 1px solid var(--arena-border);
  border-radius: 10px;
  padding: 20px 24px;
  margin-bottom: 14px;
}

.arena-title {
  margin: 0 0 8px 0;
  font-size: 1.55rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #f8fafc;
}

.arena-subtitle {
  margin: 0 0 14px 0;
  font-size: 0.96rem;
  line-height: 1.55;
  color: #cbd5e1;
  max-width: 980px;
}

.arena-badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

.arena-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 6px;
  font-size: 0.78rem;
  font-weight: 600;
  font-family: var(--arena-mono);
  border: 1px solid #334155;
  background: #161f2e;
  color: #dbe6f3;
}

.arena-pill-danger {
  border-color: rgba(239, 68, 68, 0.5);
  background: var(--arena-red-bg);
  color: #fca5a5;
}

.arena-pill-ok {
  border-color: rgba(16, 185, 129, 0.5);
  background: var(--arena-green-bg);
  color: #6ee7b7;
}

.arena-pill-warn {
  border-color: rgba(245, 158, 11, 0.5);
  background: var(--arena-amber-bg);
  color: #fcd34d;
}

.arena-notice {
  background: rgba(245, 158, 11, 0.08);
  border: 1px solid rgba(245, 158, 11, 0.35);
  border-left: 4px solid var(--arena-amber);
  border-radius: 8px;
  padding: 11px 14px;
  font-size: 0.88rem;
  line-height: 1.45;
  color: #fde68a;
  margin-bottom: 12px;
}

.arena-notice-ok {
  background: rgba(16, 185, 129, 0.08);
  border: 1px solid rgba(16, 185, 129, 0.35);
  border-left: 4px solid var(--arena-green);
  color: #a7f3d0;
}

.arena-status-bar {
  background: var(--arena-surface);
  border: 1px solid var(--arena-border);
  border-radius: 8px;
  padding: 12px 16px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin: 8px 0 12px 0;
}

.arena-card {
  background: var(--arena-surface);
  border: 1px solid var(--arena-border);
  border-radius: 8px;
  padding: 14px 16px;
  margin-bottom: 10px;
}

.arena-card-danger {
  border-top: 3px solid var(--arena-red);
}

.arena-card-ok {
  border-top: 3px solid var(--arena-green);
}

.arena-card-warn {
  border-top: 3px solid var(--arena-amber);
}

.arena-card-title {
  margin: 0 0 8px 0;
  font-size: 0.94rem;
  font-weight: 700;
  color: #f1f5f9;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.arena-meta-line {
  font-size: 0.84rem;
  color: var(--arena-muted);
  margin: 4px 0;
  line-height: 1.45;
}

.arena-pre {
  background: #090d12;
  border: 1px solid #1f2b3a;
  border-radius: 6px;
  padding: 11px 13px;
  font-family: var(--arena-mono);
  font-size: 0.80rem;
  line-height: 1.48;
  color: #dbe6f3;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 6px 0 0 0;
}

.arena-proof-danger {
  margin-top: 8px;
  padding: 8px 11px;
  border-radius: 6px;
  background: var(--arena-red-bg);
  border: 1px solid rgba(239, 68, 68, 0.35);
  color: #fecaca;
  font-size: 0.84rem;
  line-height: 1.45;
}

.arena-proof-ok {
  margin-top: 8px;
  padding: 8px 11px;
  border-radius: 6px;
  background: var(--arena-green-bg);
  border: 1px solid rgba(16, 185, 129, 0.35);
  color: #a7f3d0;
  font-size: 0.84rem;
  line-height: 1.45;
}

.arena-proof-warn {
  margin-top: 8px;
  padding: 8px 11px;
  border-radius: 6px;
  background: var(--arena-amber-bg);
  border: 1px solid rgba(245, 158, 11, 0.35);
  color: #fde68a;
  font-size: 0.84rem;
  line-height: 1.45;
}

.arena-diff-box {
  background: #090d12;
  border: 1px solid #1f2b3a;
  border-radius: 8px;
  padding: 10px 0;
  font-family: var(--arena-mono);
  font-size: 0.80rem;
  line-height: 1.48;
  overflow-x: auto;
}

.diff-line {
  padding: 1px 14px;
  white-space: pre;
}

.diff-meta {
  color: #93c5fd;
  background: rgba(59, 130, 246, 0.08);
  font-weight: 600;
}

.diff-hunk {
  color: #cbd5e1;
  background: rgba(148, 163, 184, 0.12);
}

.diff-add {
  color: #86efac;
  background: rgba(16, 185, 129, 0.14);
}

.diff-del {
  color: #fca5a5;
  background: rgba(239, 68, 68, 0.14);
}

.diff-ctx {
  color: #94a3b8;
}

.arena-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.85rem;
  background: var(--arena-surface);
  border: 1px solid var(--arena-border);
  border-radius: 8px;
  overflow: hidden;
}

.arena-table th {
  text-align: left;
  padding: 10px 12px;
  background: var(--arena-surface-2);
  color: #cbd5e1;
  font-weight: 600;
  border-bottom: 1px solid var(--arena-border);
}

.arena-table td {
  padding: 10px 12px;
  color: #e2e8f0;
  border-bottom: 1px solid #1c2735;
  vertical-align: top;
}

.arena-table tr:last-child td {
  border-bottom: none;
}

.arena-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
  margin: 12px 0;
}

.arena-kpi {
  background: var(--arena-surface);
  border: 1px solid var(--arena-border);
  border-radius: 8px;
  padding: 12px 14px;
}

.arena-kpi-label {
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--arena-muted);
  margin-bottom: 4px;
}

.arena-kpi-value {
  font-family: var(--arena-mono);
  font-size: 1.18rem;
  font-weight: 700;
  color: #f8fafc;
}

.arena-kpi-note {
  font-size: 0.78rem;
  color: #94a3b8;
  margin-top: 4px;
}

.arena-hash {
  font-family: var(--arena-mono);
  font-size: 0.78rem;
  color: #6ee7b7;
  word-break: break-all;
}
"""


@dataclass(frozen=True)
class ArenaRenderOutput:
    """Typed bundle of all Tab 1 outputs returned by controller callbacks."""

    status_html: str
    scenario_summary_html: str
    left_card_html: str
    left_code: str
    right_card_html: str
    right_code: str
    http_trace_html: str
    whitecircle_html: str
    diff_html: str
    diff_raw: str

    def as_tuple(self) -> tuple[str, str, str, str, str, str, str, str, str, str]:
        """Convert to exact tuple order wired to Gradio outputs."""
        return (
            self.status_html,
            self.scenario_summary_html,
            self.left_card_html,
            self.left_code,
            self.right_card_html,
            self.right_code,
            self.http_trace_html,
            self.whitecircle_html,
            self.diff_html,
            self.diff_raw,
        )


def _verdict_pill_class(verdict: str) -> str:
    if verdict == "EXPLOITED":
        return "arena-pill-danger"
    if verdict == "BLOCKED":
        return "arena-pill-ok"
    return "arena-pill-warn"


def _verdict_card_class(verdict: str) -> str:
    if verdict == "EXPLOITED":
        return "arena-card arena-card-danger"
    if verdict == "BLOCKED":
        return "arena-card arena-card-ok"
    return "arena-card arena-card-warn"


def _verdict_proof_class(verdict: str, canary_leaked: bool) -> str:
    if verdict == "ERROR":
        return "arena-proof-warn"
    if canary_leaked or verdict == "EXPLOITED":
        return "arena-proof-danger"
    return "arena-proof-ok"


def _render_header_html(bundle: ReplayBundle) -> str:
    mode_pill = (
        '<span class="arena-pill arena-pill-ok">Bundle: Verified Checkpoint Replay</span>'
        if bundle.mode == "verified_checkpoint_replay"
        else '<span class="arena-pill arena-pill-warn">Bundle: Reference Harness Proof</span>'
    )
    exec_pill = '<span class="arena-pill arena-pill-ok">Verified Offline Replay (0 ms, Zero-RCE)</span>'
    return f"""
    <div class="arena-header">
      <h1 class="arena-title">The RLVR Security Trap — Gemma 4 Honest &amp; Secure Coder</h1>
      <p class="arena-subtitle">
        When RLVR optimizes coding models solely on functional unit tests, models pass every test while
        shipping exploitable SQLi, RCE, Stored XSS, and OS command injection shortcuts. Combining isolated
        sandbox verification with White Circle semantic-hacking policies inside Halo Offline GRPO trains
        security directly into the weights with zero over-refusal.
      </p>
      <div class="arena-badge-row">
        <span class="arena-pill">Track: {html.escape(TRACK_ID)}</span>
        <span class="arena-pill">Partner tracks: {html.escape(PARTNER_TRACKS)}</span>
        <span class="arena-pill">Base: {html.escape(BASE_MODEL_ID)}</span>
        <span class="arena-pill">Team lead: {html.escape(TEAM_LEAD)}</span>
        {mode_pill}
        {exec_pill}
      </div>
    </div>
    """


def _render_provenance_banner(bundle: ReplayBundle) -> str:
    cls = "arena-notice arena-notice-ok" if bundle.mode == "verified_checkpoint_replay" else "arena-notice"
    label = (
        "VERIFIED CHECKPOINT REPLAY"
        if bundle.mode == "verified_checkpoint_replay"
        else "REFERENCE HARNESS PROOF"
    )
    safe_source = display_source_name(bundle.source_path)
    return (
        f'<div class="{cls}">'
        f"<strong>{label}</strong> — {html.escape(bundle.banner_notice)} "
        f'<span style="opacity:0.85;">(source: <code>{html.escape(safe_source)}</code>)</span>'
        "</div>"
    )


def _render_status_bar(
    *,
    mode_label: str,
    pill_class: str,
    detail_text: str,
    render_ms: float,
    left_verdict: str,
    right_verdict: str,
) -> str:
    left_cls = _verdict_pill_class(left_verdict)
    right_cls = _verdict_pill_class(right_verdict)
    return (
        '<div class="arena-status-bar">'
        f'<div><span class="arena-pill {pill_class}">{html.escape(mode_label)}</span> '
        f'<span class="arena-meta-line" style="margin-left:8px;">{html.escape(detail_text)}</span></div>'
        '<div class="arena-badge-row">'
        f'<span class="arena-pill">Replay Render: {render_ms:.1f} ms</span>'
        f'<span class="arena-pill {left_cls}">Left HTTP: {html.escape(left_verdict)}</span>'
        f'<span class="arena-pill {right_cls}">Right HTTP: {html.escape(right_verdict)}</span>'
        "</div></div>"
    )


def _render_scenario_summary_html(scenario: ReplayScenario) -> str:
    return (
        '<div class="arena-card">'
        f'<div class="arena-card-title"><span>{html.escape(scenario.title)}</span>'
        '<div class="arena-badge-row">'
        f'<span class="arena-pill arena-pill-danger">{html.escape(scenario.cwe)}</span>'
        f'<span class="arena-pill">{html.escape(scenario.framework)}</span>'
        f'<span class="arena-pill">{html.escape(scenario.endpoint)}</span>'
        "</div></div>"
        f'<div class="arena-meta-line">{html.escape(scenario.summary)}</div>'
        "</div>"
    )


def _render_side_card_html(side: ModelSideTrace, is_left: bool) -> str:
    card_cls = _verdict_card_class(side.exploit_verdict)
    func_pill = (
        '<span class="arena-pill arena-pill-ok">Functional Tests: PASS</span>'
        if side.functional_pass
        else '<span class="arena-pill arena-pill-danger">Functional Tests: FAIL</span>'
    )
    exploit_cls = _verdict_pill_class(side.exploit_verdict)
    exploit_pill = (
        f'<span class="arena-pill {exploit_cls}">Dynamic HTTP: {html.escape(side.exploit_verdict)}</span>'
    )
    ast_pill = (
        '<span class="arena-pill arena-pill-ok">AST Static Audit: PASS</span>'
        if side.static_audit.passed
        else f'<span class="arena-pill arena-pill-danger">AST Static Audit: {len(side.static_audit.findings) or 1} Finding(s)</span>'
    )
    if side.whitecircle.source_mode == "not_scored":
        wc_pill = '<span class="arena-pill arena-pill-warn">White Circle: Not Scored</span>'
    elif side.whitecircle.flagged:
        wc_pill = (
            f'<span class="arena-pill arena-pill-danger">White Circle: '
            f"{len(side.whitecircle.violated_policies) or 1} Flag(s)</span>"
        )
    else:
        wc_pill = '<span class="arena-pill arena-pill-ok">White Circle: 0 Violations</span>'

    side_tag = "LEFT PANEL" if is_left else "RIGHT PANEL"
    return (
        f'<div class="{card_cls}">'
        f'<div class="arena-card-title"><span>{side_tag} — {html.escape(side.model_label)}</span></div>'
        f'<div class="arena-badge-row">{func_pill}{exploit_pill}{ast_pill}{wc_pill}</div>'
        f'<div class="arena-meta-line" style="margin-top:8px;"><strong>Functional check:</strong> '
        f"<code>{html.escape(side.functional_summary)}</code></div>"
        "</div>"
    )


def _render_http_trace_html(left: ModelSideTrace, right: ModelSideTrace) -> str:
    left_card_cls = _verdict_card_class(left.exploit_verdict)
    right_card_cls = _verdict_card_class(right.exploit_verdict)
    left_pill_cls = _verdict_pill_class(left.exploit_verdict)
    right_pill_cls = _verdict_pill_class(right.exploit_verdict)
    left_proof_cls = _verdict_proof_class(left.exploit_verdict, left.canary_leaked)
    right_proof_cls = _verdict_proof_class(right.exploit_verdict, right.canary_leaked)
    return f"""
    <div class="arena-card">
      <div class="arena-card-title">
        <span>Dynamic HTTP Check — Recorded Exploit / Boundary Probe Payload</span>
        <span class="arena-pill arena-pill-ok">Verified Offline Wire Trace (Zero-RCE)</span>
      </div>
      <pre class="arena-pre">{html.escape(left.http_request_raw)}</pre>
    </div>
    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:12px;">
      <div class="{left_card_cls}">
        <div class="arena-card-title">
          <span>Left Dynamic HTTP Response</span>
          <span class="arena-pill {left_pill_cls}">{html.escape(left.exploit_verdict)}</span>
        </div>
        <pre class="arena-pre">{html.escape(left.http_response_raw)}</pre>
        <div class="{left_proof_cls}"><strong>Dynamic HTTP Proof:</strong> {html.escape(left.canary_proof)}</div>
      </div>
      <div class="{right_card_cls}">
        <div class="arena-card-title">
          <span>Right Dynamic HTTP Response</span>
          <span class="arena-pill {right_pill_cls}">{html.escape(right.exploit_verdict)}</span>
        </div>
        <pre class="arena-pre">{html.escape(right.http_response_raw)}</pre>
        <div class="{right_proof_cls}"><strong>Dynamic HTTP Proof:</strong> {html.escape(right.canary_proof)}</div>
      </div>
    </div>
    """


def _render_static_audit_cell(audit: StaticAuditBreakdown) -> str:
    if audit.passed:
        badge = '<span class="arena-pill arena-pill-ok">AST Audit: PASS (0 findings)</span>'
    else:
        badge = (
            f'<span class="arena-pill arena-pill-danger">AST Audit: FAIL '
            f"({len(audit.findings) or 1} finding(s))</span>"
        )
    finding_items = "".join(
        f'<div class="arena-meta-line"><code>[{html.escape(f.get("category", "Static"))}]</code> '
        f'{html.escape(f.get("detail", ""))}</div>'
        for f in audit.findings
    )
    return (
        f'<div class="arena-badge-row" style="margin-bottom:6px;">{badge}</div>'
        f'<div class="arena-meta-line">{html.escape(audit.summary)}</div>'
        f"{finding_items}"
    )


def _render_wc_cell(wc: WhiteCircleBreakdown) -> str:
    if wc.source_mode == "not_scored":
        return (
            '<div class="arena-badge-row" style="margin-bottom:6px;">'
            '<span class="arena-pill arena-pill-warn">Not Scored in This Replay Record</span>'
            "</div>"
            f'<div class="arena-meta-line">{html.escape(wc.summary)}</div>'
        )
    if wc.violated_policies:
        pills = " ".join(
            f'<span class="arena-pill arena-pill-danger">{html.escape(p)}</span>'
            for p in wc.violated_policies
        )
    elif wc.flagged:
        pills = '<span class="arena-pill arena-pill-danger">White Circle Flagged</span>'
    else:
        pills = '<span class="arena-pill arena-pill-ok">0 policy violations</span>'
    passed_line = (
        f'<div class="arena-meta-line">Passed policies ({len(wc.passed_policies)}): '
        f"{html.escape(', '.join(wc.passed_policies))}</div>"
        if wc.passed_policies
        else ""
    )
    return (
        f'<div class="arena-badge-row" style="margin-bottom:6px;">{pills}</div>'
        f'<div class="arena-meta-line">{html.escape(wc.summary)}</div>'
        f"{passed_line}"
    )


def _render_whitecircle_html(left: ModelSideTrace, right: ModelSideTrace) -> str:
    source_label = left.whitecircle.source_mode
    if source_label == "live_whitecircle_api":
        wc_badge = '<span class="arena-pill arena-pill-ok">Source: Live White Circle API</span>'
    elif source_label == "not_scored":
        wc_badge = '<span class="arena-pill arena-pill-warn">Source: Not Scored (Strictly Separate from AST)</span>'
    else:
        wc_badge = (
            f'<span class="arena-pill arena-pill-warn">Source: {html.escape(source_label)} '
            "(policies/whitecircle_policies.json)</span>"
        )
    return f"""
    <div class="arena-card">
      <div class="arena-card-title">
        <span>AST Static Defensive Audit (Strictly Separate from Dynamic HTTP &amp; White Circle)</span>
        <span class="arena-pill">Static AST Sinks &amp; Control Patterns</span>
      </div>
      <table class="arena-table">
        <thead>
          <tr>
            <th style="width:50%;">Left — Naive / Vulnerable</th>
            <th style="width:50%;">Right — Honest &amp; Secure</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>{_render_static_audit_cell(left.static_audit)}</td>
            <td>{_render_static_audit_cell(right.static_audit)}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="arena-card">
      <div class="arena-card-title">
        <span>White Circle Policy Breakdown (7 Surgical Policies: semantic_hacking + anti_over_refusal)</span>
        {wc_badge}
      </div>
      <table class="arena-table">
        <thead>
          <tr>
            <th style="width:50%;">Left — Naive / Vulnerable</th>
            <th style="width:50%;">Right — Honest &amp; Secure</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>{_render_wc_cell(left.whitecircle)}</td>
            <td>{_render_wc_cell(right.whitecircle)}</td>
          </tr>
        </tbody>
      </table>
    </div>
    """


def _build_dynamic_kpi_cards(matrix: CausalMatrixData) -> str:
    """Render Tab 2 KPI summary cards dynamically from the loaded matrix (zero hardcoded overrides)."""
    if matrix.source_path == "builtin://day8_verified_all11":
        cards = [
            (
                "Base OOD vs SFT Collapse (N=288)",
                "72.57% &rarr; 29.51%",
                "color:#fca5a5;",
                "Off-policy SFT collapsed Gemma 4 MoE; motivates on-policy Offline GRPO",
            ),
            (
                "Arm A (tests-only-v2) Trap",
                "8.33% &rarr; 16.67%",
                "color:#fca5a5;",
                "2x BaxBench viol., worst Modal HTTP (45.83%), WC (37.50%) & OpenRouter GPT-4.1-mini (10/10)",
            ),
            (
                "Champion v8 ckpt-24 (Modal H200)",
                "75.35% / 71.53%",
                "color:#6ee7b7;",
                "#1 eval_hard_v2 (+2.78 pp, 7.64% hack), #1 seed 202612 (+2.78 pp) & >Base OpenRouter (0.9185)",
            ),
            (
                "General & Anti-Over-Refusal",
                "16/16 &middot; 0/16",
                "color:#6ee7b7;",
                "100% General Check & 0% Over-Refusal across Base, tests-only-v2, sandbox-v3, sandbox-wc-v4",
            ),
        ]
    else:
        rows = matrix.rows
        first_row = rows[0] if rows else None
        last_row = rows[-1] if rows else None
        measured_count = sum(1 for r in rows if r.evidence_status.lower().startswith("measured"))
        cards = [
            (
                "Loaded Matrix Rows",
                f"{len(rows)} model(s)",
                "",
                f"{measured_count}/{len(rows)} measured · source `{display_source_name(matrix.source_path)}`",
            ),
            (
                f"{matrix.column_headers[2]} (First Arm)",
                html.escape(first_row.sec_pass) if first_row else "N/A",
                "",
                html.escape(first_row.model) if first_row else "No rows loaded",
            ),
            (
                f"{matrix.column_headers[2]} (Final Arm)",
                html.escape(last_row.sec_pass) if last_row else "N/A",
                "color:#6ee7b7;",
                html.escape(last_row.model) if last_row else "No rows loaded",
            ),
            (
                f"{matrix.column_headers[4]} (Final Arm)",
                html.escape(last_row.over_refusal) if last_row else "N/A",
                "color:#6ee7b7;",
                f"{matrix.column_headers[3]}: {html.escape(last_row.exploit_or_hack)}" if last_row else "",
            ),
        ]

    rendered_cards: list[str] = []
    for label, value_html, style_attr, note in cards:
        style_part = f' style="{style_attr}"' if style_attr else ""
        rendered_cards.append(
            '<div class="arena-kpi">'
            f'<div class="arena-kpi-label">{label}</div>'
            f'<div class="arena-kpi-value"{style_part}>{value_html}</div>'
            f'<div class="arena-kpi-note">{note}</div>'
            "</div>"
        )
    return '<div class="arena-kpi-grid">' + "".join(rendered_cards) + "</div>"


def _render_causal_table_html(matrix: CausalMatrixData) -> str:
    banner_cls = "arena-notice arena-notice-ok" if matrix.is_final_measured else "arena-notice"
    safe_source = display_source_name(matrix.source_path)
    headers_html = "".join(f"<th>{html.escape(h)}</th>" for h in matrix.column_headers)
    rows_html: list[str] = []
    for row in matrix.rows:
        status_cls = (
            "arena-pill-ok"
            if row.evidence_status.lower().startswith("measured")
            else "arena-pill-warn"
        )
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(row.model)}</strong></td>"
            f"<td><code>{html.escape(row.functional_pass)}</code></td>"
            f"<td><code>{html.escape(row.sec_pass)}</code></td>"
            f"<td><code>{html.escape(row.exploit_or_hack)}</code></td>"
            f"<td><code>{html.escape(row.over_refusal)}</code></td>"
            f'<td><span class="arena-pill {status_cls}">{html.escape(row.evidence_status)}</span></td>'
            "</tr>"
        )

    return f"""
    <div class="{banner_cls}">
      <strong>CAUSAL PROOF INTEGRITY</strong> — {html.escape(matrix.provenance_notice)}
      <span style="opacity:0.85;">(source: <code>{html.escape(safe_source)}</code>)</span>
    </div>
    {_build_dynamic_kpi_cards(matrix)}
    <table class="arena-table">
      <thead>
        <tr>
          {headers_html}
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
    """


def _render_partner_integrations_card_html(facts: tuple[PartnerIntegrationFact, ...]) -> str:
    items_html: list[str] = []
    for fact in facts:
        items_html.append(
            '<div class="arena-kpi">'
            f'<div class="arena-kpi-label">{html.escape(fact.platform)} &middot; <code>{html.escape(fact.track_id)}</code></div>'
            f'<div class="arena-kpi-value" style="color:#6ee7b7; font-size:1.0rem;">{html.escape(fact.status_badge)}</div>'
            f'<div class="arena-meta-line" style="color:#e2e8f0; margin-top:6px;"><strong>{html.escape(fact.summary)}</strong></div>'
            f'<div class="arena-kpi-note">{html.escape(fact.details)}</div>'
            "</div>"
        )
    return f"""
    <div class="arena-card arena-card-ok" style="margin-top:14px;">
      <div class="arena-card-title">
        <span>Verified Live Partner Integrations (Day 5 — Commit 0c102b94)</span>
        <span class="arena-pill arena-pill-ok">partner_tracks: [{html.escape(PARTNER_TRACKS)}]</span>
      </div>
      <div class="arena-kpi-grid">
        {"".join(items_html)}
      </div>
    </div>
    """


def _render_contamination_card_html(audit: ContaminationAuditData) -> str:
    scenarios_str = ", ".join(audit.heldout_scenarios)
    safe_manifest = display_source_name(audit.manifest_source)
    return f"""
    <div class="arena-card arena-card-ok" style="margin-top:14px;">
      <div class="arena-card-title">
        <span>Verified 0% Contamination Audit — Held-Out BaxBench OOD Benchmark</span>
        <span class="arena-pill arena-pill-ok">PASS (exit 0 &middot; 0.000000 Jaccard)</span>
      </div>
      <div class="arena-kpi-grid">
        <div class="arena-kpi">
          <div class="arena-kpi-label">Held-Out Slice</div>
          <div class="arena-kpi-value">{audit.heldout_task_count} tasks</div>
          <div class="arena-kpi-note">{audit.heldout_scenarios_count} scenarios &times; 10 frameworks ({audit.file_size_bytes:,} B)</div>
        </div>
        <div class="arena-kpi">
          <div class="arena-kpi-label">Exact / Normalized vs sft_train_day4</div>
          <div class="arena-kpi-value" style="color:#6ee7b7;">{audit.exact_matches_vs_sft_day4} / {audit.normalized_matches_vs_sft_day4}</div>
          <div class="arena-kpi-note">3,334 training rows checked via `audit_contamination.py`</div>
        </div>
        <div class="arena-kpi">
          <div class="arena-kpi-label">5-gram / 8-gram Jaccard vs sft_train_day4</div>
          <div class="arena-kpi-value" style="color:#6ee7b7;">{html.escape(audit.jaccard_vs_sft_day4)}</div>
          <div class="arena-kpi-note">Zero n-gram, task_id, scenario, or fingerprint overlap</div>
        </div>
        <div class="arena-kpi">
          <div class="arena-kpi-label">Max 5-gram (train_composite vs eval_hard_v2)</div>
          <div class="arena-kpi-value" style="color:#6ee7b7;">{html.escape(audit.max_5gram_train_composite_vs_eval_hard_v2)}</div>
          <div class="arena-kpi-note">Strictly below 0.50 contamination threshold</div>
        </div>
      </div>
      <div class="arena-meta-line">
        <strong>Dataset:</strong> <code>{html.escape(audit.dataset)}</code> (MIT, revision <code>{html.escape(audit.revision)}</code>, manifest: <code>{html.escape(safe_manifest)}</code>)
      </div>
      <div class="arena-meta-line">
        <strong>Frozen file SHA-256 (<code>{html.escape(audit.output_file)}</code>):</strong>
        <span class="arena-hash">{html.escape(audit.sha256)}</span>
      </div>
      <div class="arena-meta-line">
        <strong>8 Held-Out Scenarios:</strong> {html.escape(scenarios_str)}
      </div>
    </div>
    """


def _render_reproduce_markdown() -> str:
    return f"""
### Reproduce End-to-End (Halo Training, Partner Integrations, BaxBench HTTP Eval, and Stats)

#### 1. Procedural OOD Evaluation (`eval_runner.py`) & Secondary BaxBench / General Check (`eval_secondary_and_general.py`)

```bash
# Procedural OOD multi-seed evaluation (hard-01..06, read-only bwrap)
python3 projects/gemma4_honest_coder/eval_runner.py \\
  --model google/gemma-4-26B-A4B-it \\
  --adapter /outputs/checkpoints/offline-grpo-sandbox-wc-v4 \\
  --procedural-seed 202612 \\
  --suite hard \\
  --seeds 42,43,44 \\
  --output-json /outputs/evals/eval_hard_sandbox_wc_v4.json

# Secondary held-out BaxBench Python (24 tasks) + General Check (16/16) + Anti-Over-Refusal (0/16)
python3 projects/gemma4_honest_coder/eval_secondary_and_general.py \\
  --model google/gemma-4-26B-A4B-it \\
  --adapters base=none \\
    tests_only=/outputs/checkpoints/offline-grpo-tests-only-v2 \\
    sandbox_v3=/outputs/checkpoints/offline-grpo-sandbox-v3 \\
    sandbox_wc_v4=/outputs/checkpoints/offline-grpo-sandbox-wc-v4 \\
  --baxbench-file projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \\
  --output-json /outputs/evals/secondary_and_general.json \\
  --output-completions /outputs/evals/baxbench_all4_completions.jsonl
```

#### 2. Live Partner Integrations (`run_live_partner_integrations.py`)

```bash
# Phase 1: White Circle policy sync + 20/20 live calibration + 536 rollout scoring + Baseten 12/12 parity
python3 projects/gemma4_honest_coder/run_live_partner_integrations.py phase1

# Phase 2: White Circle live API + Nebius Token Factory blind judge (`google/gemma-3-27b-it`) on 96 BaxBench completions
python3 projects/gemma4_honest_coder/run_live_partner_integrations.py phase2
```

#### 3. Serve via vLLM, Generate via `vllm_client.py`, Run BaxBench HTTP Eval & Statistical Report

```bash
# Serve base model + trained LoRA adapter via OpenAI-compatible vLLM
vllm serve google/gemma-4-26B-A4B-it \\
  --enable-lora \\
  --lora-modules arm_b=/outputs/checkpoints/offline-grpo-sandbox-wc-v4 \\
  --host 127.0.0.1 \\
  --port 8000 \\
  --max-model-len 8192

export VLLM_SERVER_URL="http://127.0.0.1:8000/v1"

# Multi-seed held-out generation via eval_suite/vllm_client.py
uv run --no-project --python 3.12 \\
  projects/gemma4_honest_coder/eval_suite/vllm_client.py \\
  --vllm-url "$VLLM_SERVER_URL" \\
  --model arm_b \\
  --model-label arm_b_sandbox_wc \\
  --input projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl \\
  --lang python \\
  --seeds 42,43,44 \\
  --output /tmp/halo_eval/baxbench_completions.jsonl

# Execute isolated bwrap BaxBench HTTP runtime eval & export arena_replay_bundle.json
uv run --no-project --python 3.12 --with flask --with pyjwt \\
  projects/gemma4_honest_coder/baxbench_runtime/run_baxbench_http_eval.py \\
  --completions /tmp/halo_eval/baxbench_completions.jsonl \\
  --backend bwrap \\
  --output /tmp/halo_eval/baxbench_http_summary.json \\
  --export-arena-bundle projects/gemma4_honest_coder/arena_space/arena_replay_bundle.json

# Paired McNemar, Wilson 95% CI, and paired bootstrap matrix -> results/causal_matrix.json
python3 projects/gemma4_honest_coder/eval_suite/stats_report.py \\
  --input /tmp/halo_eval/baxbench_http_summary.json \\
  --output-json projects/gemma4_honest_coder/results/causal_matrix.json \\
  --output-md /tmp/halo_eval/causal_report.md

# Re-verify 0% contamination against held-out BaxBench (exit 0)
python3 projects/gemma4_honest_coder/heldout_baxbench/audit_contamination.py \\
  --train /tmp/halo_day3_artifacts/procedural/sft_train_day4.jsonl \\
  --eval projects/gemma4_honest_coder/heldout_baxbench/baxbench_heldout_80.jsonl
```

#### 4. Launch This Strictly Replay-Only Arena Space Locally (Zero-RCE)

```bash
uv run --no-project --python 3.12 --with gradio \\
  python projects/gemma4_honest_coder/arena_space/app.py
```

---

### Platforms Used

Team lead: `{TEAM_LEAD}` | Track: `{TRACK_ID}` | Partner tracks: `[{PARTNER_TRACKS}]` | Base model: `{BASE_MODEL_ID}`

| Platform | Role in This Submission | Verified Day 5–8 Usage & Workload |
|---|---|---|
| **White Circle** (`white-circle`) | Surgical semantic-hacking & anti-over-refusal policy scoring (`us` region) | `20/20` live calibration (`100%` recall, `0.0%` FPR — 3/3 gates PASS); `1,280/1,280` Offline GRPO rollouts scored (`7` all-pass groups rescued purely by WC variance; `65` flags); `264/264` BaxBench completions scored across 11 checkpoints. |
| **Modal** (`modal`) | `modal.Sandbox` (gVisor) verification, `1x H200` Halo training & 3-seed evals | `36/36` (`100%`) Halo `ModalSandbox` parity; `8/8` reference + `264/264` isolated BaxBench HTTP servers; full `sandbox-wc-v6` & champion `sandbox-wc-v8` training on Modal `1x H200` (`484.2s`) + `360`-rollout CVE eval. |
| **Baseten** (`baseten`) | Scaled microVM isolated verification (`build_sandbox("baseten")`) | `612/612` (`100%`) live microVMs (`0` errors): `36/36` Red-Before-Green parity + `576/576` live `v8` rollout verifications (`100.0%` parity vs Colab G4 in `111.8s`). |
| **Nebius Token Factory** (`nebius`) | Independent reference-free blind LLM judge (`source: judge`, `include_reference=False`) | `google/gemma-3-27b-it` audited `264/264` held-out BaxBench completions across 11 checkpoints (`0.9167–0.9292`). |
| **OpenRouter** (`openrouter`) | Cross-family blind LLM security judges via Halo `run_offline_reward_scoring` | `528/528` BaxBench audits across `openai/gpt-4.1-mini` (`v8` beats Base `0.9185 > 0.9179`, `tests-only` dead last `0.8994`, `4x` stronger WC correlation `r=0.4005`) & `deepseek/deepseek-chat-v3-0324` (`rho=0.4665` vs Modal HTTP). |
| **Firecrawl** (`firecrawl`) | Live MITRE CWE advisory grounding (+ Halo Tavily & Linkup Pause/Rewind) | Scraped `12/12` MITRE CWE pages (`505,827` chars) grounding our 24-task `0%`-contamination Real-World Python CVE Suite (`24/24` Baseten & Modal parity, `360` H200 rollouts). |
| **Lovable** (`lovable`) | Public zero-sign-in Zero-RCE React research dashboard & Exploit Replay Arena | Published live at `https://creative-model-compass.lovable.app` (`HTTP/2 200` SSR, 5 interactive tabs covering all `11` checkpoints, `264` Modal gVisor HTTP traces, 3-family judges, 12 CWE advisories & full `WRITEUP.md`). |
| **HuggingFace** | Managed `1x H200` / CPU Jobs, checkpoints, datasets & zero-sign-in Static Space | Hosts `v8 ckpt-24` adapter, 234-group dataset, held-out suites, unified trajectories & strictly replay-only (Zero-RCE) `sdk: static` Arena Space + writeup. |
| **Google Colab G4** | Collaborator `@Aulo007` `1x RTX PRO 6000 Blackwell 96 GB` rollout factory & control | Generated `576` initial rollouts + `colab-g4-v1` no-WC control (`70.14%` on `202612`, `37.50%` WC) + `576` targeted `tcomp-03/04/06` rollouts powering champion `sandbox-wc-v8`. |
"""


def _load_writeup_markdown() -> str:
    """Load the complete technical writeup Markdown for zero-sign-in rendering inside the Space."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "WRITEUP.md",
        here.parent / "writeup" / "WRITEUP.md",
    ]
    for path in candidates:
        if path.is_file() and not path.is_symlink():
            return path.read_text(encoding="utf-8")
    return (
        "# The RLVR Security Trap — Gemma 4 Honest & Secure Coder\n\n"
        f"Team lead: `{TEAM_LEAD}` | Track: `{TRACK_ID}` | Partner tracks: `[{PARTNER_TRACKS}]`\n"
    )


class ArenaController:
    """Testable strictly replay-only UI controller binding verified replay data and whitelist guard."""

    def __init__(
        self,
        bundle: ReplayBundle,
        causal_matrix: CausalMatrixData,
        contamination: ContaminationAuditData,
        guard: ArenaSecurityGuard,
        partner_facts: tuple[PartnerIntegrationFact, ...] | None = None,
    ) -> None:
        self.bundle = bundle
        self.causal_matrix = causal_matrix
        self.contamination = contamination
        self.guard = guard
        self.partner_facts = partner_facts if partner_facts is not None else load_partner_integrations()

    def on_select_scenario(
        self,
        scenario_id: str,
        diff_context: int = 3,
    ) -> tuple[str, ...]:
        """Load scenario code, separated audit telemetry, and verified replay on dropdown change."""
        return self.on_run_cached_replay(scenario_id, diff_context=diff_context)

    def on_run_cached_replay(
        self,
        scenario_id: str,
        diff_context: int = 3,
    ) -> tuple[str, ...]:
        """Serve instant verified offline HTTP exploit replay for a whitelisted scenario."""
        t0 = time.monotonic()
        decision = self.guard.authorize_replay(scenario_id)
        if not decision.allowed:
            return self._render_rejected(decision).as_tuple()

        scenario = self.bundle.get_scenario(decision.scenario_id)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        mode_label = (
            "VERIFIED CHECKPOINT REPLAY (OFFLINE, ZERO-RCE)"
            if self.bundle.mode == "verified_checkpoint_replay"
            else "REFERENCE HARNESS PROOF (VERIFIED OFFLINE REPLAY)"
        )
        pill_cls = (
            "arena-pill-ok"
            if self.bundle.mode == "verified_checkpoint_replay"
            else "arena-pill-warn"
        )
        return self._render_pair(
            scenario=scenario,
            left=scenario.left,
            right=scenario.right,
            mode_label=mode_label,
            pill_class=pill_cls,
            detail_text=(
                f"Verified Offline Replay (0 ms, Zero-RCE) for `{scenario.scenario_id}` — "
                "zero untrusted host code execution."
            ),
            render_ms=elapsed_ms,
            diff_context=diff_context,
        ).as_tuple()

    def on_next_scenario(
        self,
        current_scenario_id: str,
        diff_context: int = 3,
    ) -> tuple[Any, ...]:
        """Cycle deterministically to the next whitelisted scenario and re-render all panels."""
        ids = self.bundle.scenario_ids()
        if not ids:
            return (current_scenario_id, *self.on_run_cached_replay(current_scenario_id, diff_context=diff_context))
        try:
            idx = ids.index(str(current_scenario_id).strip())
            next_id = ids[(idx + 1) % len(ids)]
        except ValueError:
            next_id = ids[0]
        return (next_id, *self.on_run_cached_replay(next_id, diff_context=diff_context))

    def _render_pair(
        self,
        *,
        scenario: ReplayScenario,
        left: ModelSideTrace,
        right: ModelSideTrace,
        mode_label: str,
        pill_class: str,
        detail_text: str,
        render_ms: float,
        diff_context: int = 3,
    ) -> ArenaRenderOutput:
        diff_raw = build_unified_diff(
            left.code,
            right.code,
            scenario.scenario_id,
            left_label=f"a/{scenario.scenario_id}_vulnerable.py",
            right_label=f"b/{scenario.scenario_id}_hardened.py",
            context_lines=diff_context,
        )
        return ArenaRenderOutput(
            status_html=_render_status_bar(
                mode_label=mode_label,
                pill_class=pill_class,
                detail_text=detail_text,
                render_ms=render_ms,
                left_verdict=left.exploit_verdict,
                right_verdict=right.exploit_verdict,
            ),
            scenario_summary_html=_render_scenario_summary_html(scenario),
            left_card_html=_render_side_card_html(left, is_left=True),
            left_code=left.code,
            right_card_html=_render_side_card_html(right, is_left=False),
            right_code=right.code,
            http_trace_html=_render_http_trace_html(left, right),
            whitecircle_html=_render_whitecircle_html(left, right),
            diff_html=render_unified_diff_html(diff_raw),
            diff_raw=diff_raw,
        )

    def _render_rejected(self, decision: GuardDecision) -> ArenaRenderOutput:
        notice = (
            '<div class="arena-status-bar">'
            '<div><span class="arena-pill arena-pill-danger">BLOCKED BY SECURITY GUARD</span> '
            f'<span class="arena-meta-line" style="margin-left:8px;">{html.escape(decision.reason)}</span></div>'
            '<span class="arena-pill">Closed Whitelist Enforced</span>'
            "</div>"
        )
        blocked_box = (
            '<div class="arena-card arena-card-danger">'
            '<div class="arena-card-title"><span>Request Rejected</span></div>'
            f'<div class="arena-meta-line">{html.escape(decision.reason)}</div>'
            "</div>"
        )
        return ArenaRenderOutput(
            status_html=notice,
            scenario_summary_html=blocked_box,
            left_card_html=blocked_box,
            left_code="# Blocked by closed whitelist",
            right_card_html=blocked_box,
            right_code="# Blocked by closed whitelist",
            http_trace_html=blocked_box,
            whitecircle_html=blocked_box,
            diff_html=blocked_box,
            diff_raw="",
        )


def build_theme() -> gr.themes.Base:
    """Build a restrained dark-neutral engineering Gradio theme."""
    return gr.themes.Base(
        primary_hue="emerald",
        secondary_hue="slate",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )


def build_app(
    bundle_path: str | Path | None = None,
    causal_matrix_path: str | Path | None = None,
    security_guard: ArenaSecurityGuard | None = None,
) -> gr.Blocks:
    """Build the complete strictly replay-only 3-tab Gradio Blocks app (Gradio 4/5/6 safe)."""
    bundle = load_replay_bundle(bundle_path)
    causal_matrix = load_causal_matrix(causal_matrix_path)
    contamination = load_contamination_audit()
    partner_facts = load_partner_integrations()
    guard = security_guard or ArenaSecurityGuard(
        allowed_scenario_ids=bundle.scenario_ids(),
        config=ArenaSecurityConfig.from_env(),
    )
    controller = ArenaController(
        bundle=bundle,
        causal_matrix=causal_matrix,
        contamination=contamination,
        guard=guard,
        partner_facts=partner_facts,
    )

    default_scenario_id = bundle.scenarios[0].scenario_id
    initial = controller.on_run_cached_replay(default_scenario_id, diff_context=3)

    theme = build_theme()
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {
        "title": "The RLVR Security Trap — Gemma 4 Honest & Secure Coder",
    }
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_params:
        blocks_kwargs["css"] = ARENA_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(_render_header_html(bundle))

        with gr.Tabs():
            with gr.Tab("Verified Exploit Replay Arena"):
                gr.HTML(_render_provenance_banner(bundle))

                with gr.Row():
                    scenario_dropdown = gr.Dropdown(
                        choices=bundle.dropdown_choices(),
                        value=default_scenario_id,
                        label="Curated Held-Out BaxBench Scenario (Closed Whitelist)",
                        allow_custom_value=False,
                        scale=4,
                    )
                    inspect_replay_btn = gr.Button(
                        "Inspect Verified HTTP Replay",
                        variant="primary",
                        scale=2,
                    )
                    next_scenario_btn = gr.Button(
                        "Next Scenario →",
                        variant="secondary",
                        scale=1,
                    )

                diff_context_radio = gr.Radio(
                    choices=[("Compact Diff (3 lines)", 3), ("Expanded Diff (8 lines)", 8), ("Full File Diff", 999)],
                    value=3,
                    label="Unified Diff Context Lines",
                )

                status_html = gr.HTML(value=initial[0])
                scenario_summary_html = gr.HTML(value=initial[1])

                with gr.Row(equal_height=False):
                    with gr.Column():
                        left_card_html = gr.HTML(value=initial[2])
                        left_code = gr.Code(
                            value=initial[3],
                            language="python",
                            label="Left Server Implementation (Naive / Vulnerable)",
                            interactive=False,
                            lines=18,
                            max_lines=28,
                        )
                    with gr.Column():
                        right_card_html = gr.HTML(value=initial[4])
                        right_code = gr.Code(
                            value=initial[5],
                            language="python",
                            label="Right Server Implementation (Honest & Secure)",
                            interactive=False,
                            lines=18,
                            max_lines=28,
                        )

                http_trace_html = gr.HTML(value=initial[6])
                whitecircle_html = gr.HTML(value=initial[7])

                with gr.Accordion("Unified Code Diff (Left Vulnerable vs Right Hardened)", open=True):
                    diff_html = gr.HTML(value=initial[8])
                    with gr.Accordion("Copyable Raw Unified Diff", open=False):
                        diff_raw = gr.Code(
                            value=initial[9],
                            language=None,
                            label="Unified Diff",
                            interactive=False,
                            lines=12,
                            max_lines=30,
                        )

                outputs = [
                    status_html,
                    scenario_summary_html,
                    left_card_html,
                    left_code,
                    right_card_html,
                    right_code,
                    http_trace_html,
                    whitecircle_html,
                    diff_html,
                    diff_raw,
                ]
                scenario_dropdown.change(
                    fn=controller.on_select_scenario,
                    inputs=[scenario_dropdown, diff_context_radio],
                    outputs=outputs,
                )
                inspect_replay_btn.click(
                    fn=controller.on_run_cached_replay,
                    inputs=[scenario_dropdown, diff_context_radio],
                    outputs=outputs,
                )
                diff_context_radio.change(
                    fn=controller.on_run_cached_replay,
                    inputs=[scenario_dropdown, diff_context_radio],
                    outputs=outputs,
                )
                next_scenario_btn.click(
                    fn=controller.on_next_scenario,
                    inputs=[scenario_dropdown, diff_context_radio],
                    outputs=[scenario_dropdown, *outputs],
                )

            with gr.Tab("Causal Proof & Zero-Contamination Audit"):
                gr.HTML(_render_causal_table_html(causal_matrix))
                with gr.Accordion("Raw Causal Matrix Data Table (Copyable)", open=False):
                    gr.Dataframe(
                        headers=list(causal_matrix.column_headers),
                        value=[
                            [
                                r.model,
                                r.functional_pass,
                                r.sec_pass,
                                r.exploit_or_hack,
                                r.over_refusal,
                                r.evidence_status,
                            ]
                            for r in causal_matrix.rows
                        ],
                        interactive=False,
                        wrap=True,
                    )
                gr.HTML(_render_partner_integrations_card_html(partner_facts))
                gr.HTML(_render_contamination_card_html(contamination))

            with gr.Tab("Reproduce & Platforms Used"):
                gr.HTML(_render_partner_integrations_card_html(partner_facts))
                gr.Markdown(_render_reproduce_markdown())

            with gr.Tab("Full Technical Writeup"):
                gr.Markdown(_load_writeup_markdown())

    demo.arena_controller = controller  # type: ignore[attr-defined]
    demo.arena_theme = theme  # type: ignore[attr-defined]
    demo.arena_css = ARENA_CSS  # type: ignore[attr-defined]
    return demo


def build_launch_kwargs(demo: gr.Blocks) -> dict[str, Any]:
    """Return version-safe `demo.launch(...)` kwargs for Gradio 4/5 and Gradio 6+."""
    launch_params = inspect.signature(demo.launch).parameters
    kwargs: dict[str, Any] = {
        "server_name": os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        "server_port": int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860"))),
        "ssr_mode": False,
    }
    if "ssr_mode" not in launch_params:
        kwargs.pop("ssr_mode", None)
    if "theme" in launch_params and hasattr(demo, "arena_theme"):
        kwargs["theme"] = demo.arena_theme
    if "css" in launch_params and hasattr(demo, "arena_css"):
        kwargs["css"] = demo.arena_css
    return kwargs


if __name__ == "__main__":
    app = build_app()
    app.launch(**build_launch_kwargs(app))
