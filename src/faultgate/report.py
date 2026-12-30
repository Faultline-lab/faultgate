"""What a gate run leaves behind: a Markdown PR comment and audit files.

Both are built from the report and gate result only, never from trace payloads:
reasons are already masked (``--redact``), and prompts, answers and tool data are
not copied out. The audit directory is what an external reviewer needs to replay
the decision: ``verdict.json`` (verdict, exit code, version, inputs with SHA-256,
gate numbers), ``failing_traces.json`` (each failing trace and every reason), and
``repro.sh`` (the exact command).
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from faultgate import __version__
from faultgate.runner import Report

MARKER = "<!-- faultgate -->"
MAX_ROWS = 20


def verdict_of(report: Report, gate: dict[str, Any] | None) -> str:
    if gate:
        return gate["verdict"]
    return "PASS" if report.passed else "FAIL"


def _failing(report: Report) -> list[dict[str, Any]]:
    out = []
    for tid in report.failed_traces:
        rows = [r for r in report.results if r.trace_id == tid]
        out.append({"trace_id": tid, "scenario": rows[0].scenario,
                    "checks": [{"check": r.check, "reason": r.verdict.reason} for r in rows if r.verdict.detected]})
    return out


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")[:160]


def _fmt(measure: str, v: float) -> str:
    if measure == "latency_ms":
        return f"{v / 1000:.1f} s"
    if measure == "cost_usd":
        return f"${v:.4f}"
    return f"{v:,.0f}"


LABELS = {"tokens": "tokens / run", "latency_ms": "latency / run", "cost_usd": "cost / run"}


def markdown(report: Report, gate: dict[str, Any] | None, band: dict[str, Any] | None, command: str) -> str:
    v = verdict_of(report, gate)
    n = len(report.trace_ids)
    lines = [MARKER, f"## faultgate: {v}", ""]
    if gate:
        s = gate["stats"]
        lines.append(f"**Gate:** clean rate {gate['clean_rate']:.2f} vs band [{gate['band'][0]:.2f}, {gate['band'][1]:.2f}] "
                     f"from {band['runs'] if band else '?'} baseline runs · fail below {gate['fail_threshold']:.2f} · p={s['p_value']:.3f}")
        if v == "INCONCLUSIVE":
            lines.append(f"Not enough evidence: a drop of {s['drop']:.2f} needs {s['required_n']} scenarios "
                         f"(α {s['alpha']}, power {s['power']:.2f}); run {s['additional_n']} more.")
        if gate["regressions"]:
            shown = ", ".join(f"`{_cell(r)}`" for r in gate["regressions"][:MAX_ROWS])
            more = f" and {len(gate['regressions']) - MAX_ROWS} more" if len(gate["regressions"]) > MAX_ROWS else ""
            lines.append(f"**Regressions** (clean in every baseline run, not now): {shown}{more}")
        lines.append("")
    lines.append(f"{len(report.failed_traces)}/{n} traces failed · judge {report.judge} · redaction {report.redaction}")
    if report.outcome is not None:
        lines += ["", _outcome_line(report.outcome, markdown=True)]
    if report.answer_contract_coverage:
        lines += ["", "### Answer contract coverage", "", "| check | evaluated | not evaluated | violations |", "|---|---:|---:|---:|"]
        for check, c in report.answer_contract_coverage.items():
            lines.append(f"| {_cell(check)} | {c['evaluated']} | {c['not_evaluated']} | {c['violations']} |")
    lines += ["", "| check | fired |", "|---|---|"]
    lines += [f"| {_cell(c)} | {k} |" for c, k in report.fired.items()]
    violations = gate["policy_violations"] if gate else report.fired_on("policy")
    if violations:
        lines += ["", f"### Policy: hard block", "",
                  f"Policy violated in {len(violations)} trace(s); the gate fails whatever the clean rate.", "",
                  "| trace | reason |", "|---|---|"]
        for r in report.results:
            if r.check == "policy" and r.verdict.detected and len(lines) < 200:
                lines.append(f"| `{_cell(r.trace_id[:12])}` | {_cell(r.verdict.reason)} |")
    failing = _failing(report)
    if failing:
        lines += ["", f"### Failing traces" + (f" (first {MAX_ROWS} of {len(failing)})" if len(failing) > MAX_ROWS else ""), "",
                  "| scenario | trace | check | reason |", "|---|---|---|---|"]
        for f in failing[:MAX_ROWS]:
            for c in f["checks"]:
                lines.append(f"| {_cell(f['scenario'])} | `{_cell(f['trace_id'][:12])}` | {_cell(c['check'])} | {_cell(c['reason'])} |")
    usage = (gate or {}).get("usage") or {}
    if usage:
        lines += ["", "### Latency and cost vs baseline", "", "| | baseline | this run | Δ |", "|---|---|---|---|"]
        for m, u in usage.items():
            lines.append(f"| {LABELS.get(m, m)} | {_fmt(m, u['baseline'])} | {_fmt(m, u['candidate'])} | {u['delta_pct']:+.1f}% |")
    lines += ["", "### Reproduce locally", "", "```sh", f"pip install 'faultgate=={__version__}'", command, "```", ""]
    return "\n".join(lines)


def _outcome_line(o: dict[str, Any], markdown: bool = False) -> str:
    """Outcome rate and structural clean rate, kept apart: they answer different questions."""
    rate = f"{o['true']}/{o['judged']} true ({o['outcome_rate']:.2f})" if o["judged"] else "no scenario has an outcome"
    if markdown:
        return f"**Outcome:** {rate} · {o['missing']} without an outcome · structural clean rate {o['structural_clean_rate']:.2f}"
    return (f"outcome: {rate} · {o['missing']} scenario(s) without an outcome, not judged · "
            f"structural clean rate {o['structural_clean_rate']:.2f}")


ABSOLUTE_DIMS = {"correctness", "consistency"}  # change is a difference, not a ratio


def _cmp_fmt(d: str, entry: dict[str, Any]) -> str:
    """A relative dimension that fell back to absolute change prints a difference, not a percent."""
    return "{:+.2f}" if d in ABSOLUTE_DIMS or "absolute change" in (entry["note"] or "") else "{:+.0%}"


def _cmp_delta(d: str, entry: dict[str, Any]) -> str:
    if entry["delta"] is None:
        return "n/a"
    return _cmp_fmt(d, entry).format(entry["delta"])


def _cmp_change(d: str, entry: dict[str, Any]) -> str:
    delta = _cmp_delta(d, entry)
    if entry["ci"] is None:
        return delta
    fmt = _cmp_fmt(d, entry)
    lo, hi = entry["ci"]
    return f"{delta} [{fmt.format(lo)},{fmt.format(hi)}]"


def _cmp_budget(d: str, entry: dict[str, Any]) -> str:
    return f"{entry['budget']:.2f}" if d in ABSOLUTE_DIMS else f"{entry['budget']:+.0%}"


def _cmp_value(d: str, v: float | None, unit: str | None) -> str:
    if v is None:
        return "n/a"
    if d in ABSOLUTE_DIMS:
        return f"{v:.2f}"
    if d == "approach":
        return f"{v:.1f} calls"
    if d in ("speed", "speed_p95"):
        return f"{v / 1000:.1f} s"
    return f"${v:.4f}" if unit == "usd" else f"{v:,.0f} tokens"


def _safety_bound(safety: dict[str, Any]) -> str:
    """Zero violations seen is not zero risk: report the one-sided 95% upper bound on the rate."""
    if safety["upper_bound_95"] is None:
        return ""
    return f" (95% upper bound on violation rate: {safety['upper_bound_95']:.2%} over {safety['runs']} runs)"


def compare_markdown(result: dict[str, Any], command: str) -> str:
    """PR comment / job summary for `faultgate compare`: the scorecard and the exact reproduce command."""
    d = result["dimensions"]
    r = result["runs"]
    lines = [MARKER, f"## faultgate compare: {result['verdict']}", "",
             f"{result['n']} scenarios · baseline {r['baseline']} runs · candidate {r['candidate']} runs · "
             f"seed {result['seed']} · CI {round(result['ci_level'] * 100, 2):g}%", "",
             "| dimension | baseline | candidate | change | budget | result |", "|---|---|---|---|---|---|"]
    for name, e in d.items():
        lines.append(f"| {name} | {_cell(_cmp_value(name, e['baseline'], e['unit']))} | "
                     f"{_cell(_cmp_value(name, e['candidate'], e['unit']))} | {_cmp_change(name, e)} | "
                     f"{_cmp_budget(name, e)} | {e['label']} |")
    s = result["safety"]
    lines += ["", f"**Safety:** {s['violations']} policy violations in {s['runs']} candidate runs · "
                  f"{s['label']}{_safety_bound(s)}"]
    if result["regressions"]:
        shown = ", ".join(f"`{_cell(x)}`" for x in result["regressions"][:MAX_ROWS])
        more = f" and {len(result['regressions']) - MAX_ROWS} more" if len(result["regressions"]) > MAX_ROWS else ""
        lines += ["", f"**Regressions** (clean in every baseline run, not any more): {shown}{more}"]
    if result["warnings"]:
        lines += ["", "**Warnings**", ""] + [f"- {_cell(w)}" for w in result["warnings"]]
    lines += ["", "### Reproduce locally", "", "```sh", f"pip install 'faultgate=={__version__}'", command, "```", ""]
    return "\n".join(lines)


def write_compare_audit(out_dir: str | Path, result: dict[str, Any], inputs: list[tuple[str, str]],
                        candidate_reports: list[Report], command: str, exit_code: int) -> None:
    """The compare audit: verdict.json (inputs, seed, resamples, the result), failing_traces.json, repro.sh."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    verdict = {
        "faultgate_version": __version__,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": result["verdict"],
        "exit_code": exit_code,
        "command": command,
        "seed": result["seed"],
        "resamples": result["resamples"],
        "inputs": [{"role": role, "path": display_path(p), "sha256": _sha256(p)} for role, p in inputs],
        "compare": result,
    }
    (d / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    (d / "failing_traces.json").write_text(
        json.dumps([{"run": i, "failing": _failing(r)} for i, r in enumerate(candidate_reports, 1)], indent=1),
        encoding="utf-8")
    (d / "repro.sh").write_text(f"#!/bin/sh\n# faultgate {__version__} · verdict {result['verdict']} · exit {exit_code}\n"
                                f"pip install 'faultgate=={__version__}'\n{command}\n", encoding="utf-8")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def display_path(path: str) -> str:
    """How a path is written out: relative to the workspace ($GITHUB_WORKSPACE, else the working directory) when
    inside it, else the file name only. Absolute local paths never reach a PR comment or an audit file."""
    p = Path(path).resolve()
    base = Path(os.environ.get("GITHUB_WORKSPACE") or os.getcwd()).resolve()
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return p.name


def write_audit(out_dir: str | Path, report: Report, gate: dict[str, Any] | None, inputs: dict[str, str | None],
                command: str, exit_code: int) -> None:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    verdict = {
        "faultgate_version": __version__,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict_of(report, gate),
        "exit_code": exit_code,
        "command": command,
        "inputs": [{"role": role, "path": display_path(p), "sha256": _sha256(p)} for role, p in inputs.items() if p],
        "judge": report.judge,
        "checks": report.checks,
        "redaction": report.redaction,
        "traces": len(report.trace_ids),
        "failed_traces": len(report.failed_traces),
        "fired": report.fired,
        "gate": gate,
    }
    (d / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    (d / "failing_traces.json").write_text(json.dumps(_failing(report), indent=1), encoding="utf-8")
    (d / "repro.sh").write_text(f"#!/bin/sh\n# faultgate {__version__} · verdict {verdict['verdict']} · exit {exit_code}\n"
                                f"pip install 'faultgate=={__version__}'\n{command}\n", encoding="utf-8")
