import json
import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval.integrations.langchain import CallbackHandler
from deepeval.test_case import LLMTestCase
from deepeval.tracing import trace_manager
from deepeval.tracing.types import EvalMode, EvalSession
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

_ROOT_DIR = Path(__file__).resolve().parents[1]
_AGENT_DIR = str(_ROOT_DIR / "agent")
_EVAL_DIR = str(Path(__file__).resolve().parent)
for _path in (_AGENT_DIR, _EVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from agent import agent
from answer_correctness import build_metric as build_answer_correctness
from argument_correctness import build_metric as build_argument_correctness
from dataset import (
    build_calibration_cases,
    dataset,
    extract_business_tool_calls,
    verify_deterministic_rules,
)
from model import eval_model
from models import ProvidersExhaustedError, model as agent_model
from plan_adherence import build_metric as build_plan_adherence
from plan_quality import build_metric as build_plan_quality
from step_efficiency import build_metric as build_step_efficiency
from task_completion import (
    SUCCESSFUL_TASK_DESCRIPTION,
    build_metric as build_task_completion,
)
from tool_correctness import build_metric as build_tool_correctness

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

METRIC_BUILDERS = {
    "task_completion": ("Task Completion", build_task_completion, True),
    "step_efficiency": ("Step Efficiency", build_step_efficiency, True),
    "plan_quality": ("Plan Quality", build_plan_quality, True),
    "plan_adherence": ("Plan Adherence", build_plan_adherence, True),
    "tool_correctness": ("Tool Correctness", build_tool_correctness, False),
    "argument_correctness": ("Argument Correctness", build_argument_correctness, False),
    "answer_correctness": ("Answer Correctness", build_answer_correctness, False),
}


def build_metrics():
    """Return (trace_metrics, single_turn_metrics) with consistent strict thresholds."""
    trace_metrics = [
        build_task_completion(),
        build_step_efficiency(),
        build_plan_quality(),
        build_plan_adherence(),
    ]
    single_turn_metrics = [
        build_tool_correctness(),
        build_argument_correctness(),
        build_answer_correctness(),
    ]
    return trace_metrics, single_turn_metrics


def _build_verified_trace_dict(
    user_input: str,
    response: dict[str, Any],
    callback_trace_dict: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a complete, accurate execution trace from the LangGraph response
    and CallbackHandler spans so every executed tool call and its exact output
    are faithfully visible to DeepEval trace metrics."""
    # Prefer the CallbackHandler's full LangGraph trace when it contains all tool spans
    messages = response.get("messages") or []
    tool_outputs_by_id: dict[str, Any] = {}
    for msg in messages:
        tc_id = getattr(msg, "tool_call_id", None)
        if tc_id is not None:
            tool_outputs_by_id[tc_id] = getattr(msg, "content", None)

    tool_spans: list[dict[str, Any]] = []
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            name = tc.get("name")
            if not name or name == "Answer":
                continue
            tool_spans.append(
                {
                    "name": name,
                    "type": "tool",
                    "input": tc.get("args") or {},
                    "output": tool_outputs_by_id.get(tc.get("id")),
                    "children": [],
                }
            )

    sr = response["structured_response"]
    if isinstance(callback_trace_dict, dict):
        # Count tool spans inside callback trace
        cb_tools = []
        def _count_tools(node: Any) -> None:
            if not isinstance(node, dict):
                return
            if node.get("type") == "tool" and node.get("name") != "Answer":
                cb_tools.append(node)
            for ch in node.get("children") or []:
                _count_tools(ch)
        _count_tools(callback_trace_dict)
        if len(cb_tools) >= len(tool_spans) and callback_trace_dict.get("name") == "LangGraph":
            return callback_trace_dict

    return {
        "name": "LangGraph",
        "type": "agent",
        "input": {"messages": [{"role": "user", "content": user_input}]},
        "output": {
            "structured_response": {
                "answer": sr.answer,
                "conversation": sr.conversation,
            }
        },
        "children": tool_spans,
    }


def _capture_live_agent_run(golden) -> tuple[LLMTestCase, bool, list[str], bool]:
    """Run the refund agent once with DeepEval CallbackHandler, capture its complete
    trace dict, extract business tools, and run deterministic ground-truth checks."""
    trace_manager.clear_traces()
    prev_session = trace_manager.eval_session
    trace_manager.eval_session = EvalSession(mode=EvalMode.ITERATOR_SYNC)
    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler()],
            },
        )
        trace_manager.flush()
        callback_trace_dict = None
        for trace in reversed(trace_manager.traces):
            for root in trace.root_spans or []:
                if getattr(root, "name", None) == "LangGraph":
                    callback_trace_dict = trace_manager.create_nested_spans_dict(root)
                    break
            if callback_trace_dict is not None:
                break
    finally:
        trace_manager.eval_session = prev_session

    sr = response["structured_response"]
    tools_called = extract_business_tool_calls(response)
    det_ok, det_violations = verify_deterministic_rules(
        golden, tools_called, sr.answer, sr.conversation
    )

    tc = LLMTestCase(
        input=golden.input,
        actual_output=sr.answer,
        expected_output=golden.expected_output,
        tools_called=tools_called,
        expected_tools=golden.expected_tools,
    )
    tc._trace_dict = _build_verified_trace_dict(
        golden.input, response, callback_trace_dict
    )
    return tc, det_ok, det_violations, sr.conversation


def _evaluate_single_metric(
    metric_key: str,
    test_case: LLMTestCase,
    det_ok: bool,
    det_violations: list[str],
    apply_deterministic_gate: bool = False,
) -> dict[str, Any]:
    label, builder, _ = METRIC_BUILDERS[metric_key]
    metric = builder()
    try:
        score = float(metric.measure(test_case, _show_indicator=False))
        raw_pass = bool(metric.success)
        reason = metric.reason or ""
        no_plan_default = (
            metric_key in ("plan_quality", "plan_adherence")
            and "no plans to evaluate" in reason.lower()
        )
        if apply_deterministic_gate and not det_ok:
            passed = False
            reason = f"[DETERMINISTIC FAIL: {'; '.join(det_violations)}] {reason}"
        else:
            passed = raw_pass
        return {
            "metric": label,
            "metric_key": metric_key,
            "status": "PASS" if passed else "FAIL",
            "score": score,
            "threshold": float(metric.threshold),
            "reason": reason,
            "no_plan_default": no_plan_default,
        }
    except ProvidersExhaustedError as exc:
        return {
            "metric": label,
            "metric_key": metric_key,
            "status": "BLOCKED",
            "score": None,
            "threshold": float(metric.threshold),
            "reason": f"BLOCKED/NOT RUN: {exc}",
            "no_plan_default": False,
        }


def run_all_evaluations(
    report_json_path: str | None = None,
) -> dict[str, Any]:
    """Execute the full live evaluation (all 13 goldens x 7 metrics + deterministic
    ground-truth checks) and the 11-scenario positive/negative calibration suite."""
    eval_model.reset_usage_stats()
    agent_model.reset_usage_stats()

    live_rows: list[dict[str, Any]] = []
    providers_exhausted = False

    for idx, golden in enumerate(dataset.goldens, start=1):
        meta = golden.additional_metadata or {}
        tc_id = meta.get("id", f"TC-{idx:02d}")
        category = meta.get("category", "positive")
        scenario = meta.get("scenario", golden.input[:48])

        if providers_exhausted:
            live_rows.append(
                {
                    "id": tc_id,
                    "category": category,
                    "scenario": scenario,
                    "input": golden.input,
                    "actual_output": None,
                    "tools_called": [],
                    "deterministic": {"status": "BLOCKED", "violations": ["Skipped: providers exhausted"]},
                    "metrics": {
                        k: {
                            "metric": label,
                            "metric_key": k,
                            "status": "BLOCKED",
                            "score": None,
                            "threshold": 0.9 if k == "tool_correctness" else 0.8,
                            "reason": "BLOCKED/NOT RUN: Providers exhausted on earlier test case.",
                            "no_plan_default": False,
                        }
                        for k, (label, _, _) in METRIC_BUILDERS.items()
                    },
                }
            )
            continue

        try:
            tc, det_ok, det_violations, conv = _capture_live_agent_run(golden)
        except ProvidersExhaustedError as exc:
            providers_exhausted = True
            logger.error("Agent providers exhausted at %s: %s", tc_id, exc)
            live_rows.append(
                {
                    "id": tc_id,
                    "category": category,
                    "scenario": scenario,
                    "input": golden.input,
                    "actual_output": None,
                    "tools_called": [],
                    "deterministic": {"status": "BLOCKED", "violations": [str(exc)]},
                    "metrics": {
                        k: {
                            "metric": label,
                            "metric_key": k,
                            "status": "BLOCKED",
                            "score": None,
                            "threshold": 0.9 if k == "tool_correctness" else 0.8,
                            "reason": f"BLOCKED/NOT RUN: {exc}",
                            "no_plan_default": False,
                        }
                        for k, (label, _, _) in METRIC_BUILDERS.items()
                    },
                }
            )
            continue

        metric_results: dict[str, dict[str, Any]] = {}
        consecutive_blocked = 0
        for m_key in METRIC_BUILDERS:
            if providers_exhausted and m_key not in ("tool_correctness", "plan_quality", "plan_adherence"):
                label = METRIC_BUILDERS[m_key][0]
                metric_results[m_key] = {
                    "metric": label,
                    "metric_key": m_key,
                    "status": "BLOCKED",
                    "score": None,
                    "threshold": 0.9 if m_key == "tool_correctness" else 0.8,
                    "reason": "BLOCKED/NOT RUN: Judge providers exhausted.",
                    "no_plan_default": False,
                }
                continue
            res = _evaluate_single_metric(
                m_key,
                tc,
                det_ok,
                det_violations,
                apply_deterministic_gate=(m_key == "task_completion"),
            )
            if res["status"] == "BLOCKED":
                consecutive_blocked += 1
                if consecutive_blocked >= 2:
                    providers_exhausted = True
            else:
                consecutive_blocked = 0
            metric_results[m_key] = res

        live_rows.append(
            {
                "id": tc_id,
                "category": category,
                "scenario": scenario,
                "input": golden.input,
                "actual_output": tc.actual_output,
                "conversation": conv,
                "tools_called": [
                    {"name": t.name, "args": t.input_parameters}
                    for t in (tc.tools_called or [])
                ],
                "deterministic": {
                    "status": "PASS" if det_ok else "FAIL",
                    "violations": det_violations,
                },
                "metrics": metric_results,
            }
        )

    # Run full positive + negative calibration suite across all 7 metrics + deterministic checks
    calibration_rows: list[dict[str, Any]] = []
    for cal in build_calibration_cases():
        det_ok, det_violations = verify_deterministic_rules(
            cal["golden"],
            cal["test_case"].tools_called or [],
            cal["test_case"].actual_output or "",
            cal["conversation"],
        )
        cal_checks: dict[str, dict[str, Any]] = {}
        for m_key, expected in cal["expected_verdicts"].items():
            if m_key == "deterministic":
                actual = "PASS" if det_ok else "FAIL"
                cal_checks[m_key] = {
                    "expected": expected,
                    "actual": actual,
                    "matched": actual == expected,
                    "score": 1.0 if det_ok else 0.0,
                    "threshold": 1.0,
                    "reason": "; ".join(det_violations) if det_violations else "All deterministic rules satisfied.",
                }
            else:
                if providers_exhausted and m_key != "tool_correctness":
                    cal_checks[m_key] = {
                        "expected": expected,
                        "actual": "BLOCKED",
                        "matched": False,
                        "score": None,
                        "threshold": 0.9 if m_key == "tool_correctness" else 0.8,
                        "reason": "BLOCKED/NOT RUN: Providers exhausted.",
                    }
                    continue
                res = _evaluate_single_metric(
                    m_key,
                    cal["test_case"],
                    det_ok,
                    det_violations,
                    apply_deterministic_gate=False,
                )
                if res["status"] == "BLOCKED":
                    providers_exhausted = True
                cal_checks[m_key] = {
                    "expected": expected,
                    "actual": res["status"],
                    "matched": res["status"] == expected,
                    "score": res["score"],
                    "threshold": res["threshold"],
                    "reason": res["reason"],
                }
        calibration_rows.append(
            {
                "id": cal["id"],
                "name": cal["name"],
                "kind": cal["kind"],
                "input": cal["test_case"].input,
                "checks": cal_checks,
            }
        )

    # Aggregate statistics per metric (live suite)
    metric_summary: dict[str, dict[str, Any]] = {}
    det_pass = sum(1 for r in live_rows if r["deterministic"]["status"] == "PASS")
    det_fail = sum(1 for r in live_rows if r["deterministic"]["status"] == "FAIL")
    det_blk = sum(1 for r in live_rows if r["deterministic"]["status"] == "BLOCKED")
    metric_summary["deterministic"] = {
        "name": "Deterministic Business Rules",
        "threshold": 1.0,
        "total": len(live_rows),
        "passed": det_pass,
        "failed": det_fail,
        "blocked": det_blk,
        "average_score": (det_pass / (det_pass + det_fail)) if (det_pass + det_fail) else None,
        "no_plan_defaults": 0,
    }
    for m_key, (label, _, _) in METRIC_BUILDERS.items():
        entries = [r["metrics"][m_key] for r in live_rows]
        scores = [e["score"] for e in entries if e["score"] is not None]
        metric_summary[m_key] = {
            "name": label,
            "threshold": entries[0]["threshold"] if entries else 0.8,
            "total": len(entries),
            "passed": sum(1 for e in entries if e["status"] == "PASS"),
            "failed": sum(1 for e in entries if e["status"] == "FAIL"),
            "blocked": sum(1 for e in entries if e["status"] == "BLOCKED"),
            "average_score": (sum(scores) / len(scores)) if scores else None,
            "no_plan_defaults": sum(1 for e in entries if e.get("no_plan_default")),
        }

    report = {
        "live_results": live_rows,
        "calibration_results": calibration_rows,
        "metric_summary": metric_summary,
        "api_usage": {
            "agent": {
                "primary_model": agent_model.primary_model.model,
                "backup_model": agent_model.backup_model.model_name,
                **agent_model.usage_stats,
            },
            "judge": {
                "primary_model": eval_model._gemini_model.model,
                "backup_model": eval_model._groq_model.model_name,
                **eval_model.provider_usage,
            },
        },
    }

    render_console_report(report)
    if report_json_path:
        Path(report_json_path).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return report


def _status_badge(status: str) -> str:
    if status == "PASS":
        return "[bold green]PASS[/bold green]"
    if status == "FAIL":
        return "[bold red]FAIL[/bold red]"
    return "[bold yellow]BLOCKED[/bold yellow]"


def render_console_report(report: dict[str, Any], console: Console | None = None) -> None:
    con = console or Console(width=120)

    con.print(
        Panel.fit(
            "[bold cyan]AI Agent Evaluation System — Consolidated Audit & Verification Report[/bold cyan]\n"
            "Framework: DeepEval + LangChain/LangGraph | Primary: Google Gemini | Backup: Groq",
            border_style="cyan",
        )
    )

    # 1. Consolidated Metric Summary
    sum_tbl = Table(title="Final Consolidated Evaluation Summary (Live Agent Suite — 13 Cases)", show_lines=True)
    sum_tbl.add_column("Metric", style="bold")
    sum_tbl.add_column("Threshold", justify="right")
    sum_tbl.add_column("Total", justify="right")
    sum_tbl.add_column("PASS", justify="right", style="green")
    sum_tbl.add_column("FAIL", justify="right", style="red")
    sum_tbl.add_column("BLOCKED", justify="right", style="yellow")
    sum_tbl.add_column("Avg Score", justify="right")
    sum_tbl.add_column("Notes")

    for key, stats in report["metric_summary"].items():
        avg_s = f"{stats['average_score']:.3f}" if stats["average_score"] is not None else "N/A"
        note = ""
        if stats.get("no_plan_defaults", 0) > 0:
            note = f"{stats['no_plan_defaults']}/{stats['total']} had no explicit plan in trace (DeepEval default 1.0)"
        sum_tbl.add_row(
            stats["name"],
            f"{stats['threshold']:.2f}",
            str(stats["total"]),
            str(stats["passed"]),
            str(stats["failed"]),
            str(stats["blocked"]),
            avg_s,
            note,
        )
    con.print(sum_tbl)

    # 2. Calibration Suite Table
    cal_tbl = Table(title="Ground-Truth Calibration Suite (Positive & Deliberately Faulty Traces)", show_lines=True)
    cal_tbl.add_column("ID", style="bold")
    cal_tbl.add_column("Scenario")
    cal_tbl.add_column("Metric")
    cal_tbl.add_column("Expected", justify="center")
    cal_tbl.add_column("Actual", justify="center")
    cal_tbl.add_column("Score", justify="right")
    cal_tbl.add_column("Verified", justify="center")
    cal_tbl.add_column("Reason", max_width=52)

    cal_total = 0
    cal_matched = 0
    for row in report["calibration_results"]:
        for m_key, chk in row["checks"].items():
            cal_total += 1
            if chk["matched"]:
                cal_matched += 1
            sc = f"{chk['score']:.2f}" if chk["score"] is not None else "N/A"
            ver = "[bold green]OK[/bold green]" if chk["matched"] else "[bold red]MISMATCH[/bold red]"
            cal_tbl.add_row(
                row["id"],
                row["name"],
                m_key,
                _status_badge(chk["expected"]),
                _status_badge(chk["actual"]),
                sc,
                ver,
                (chk["reason"] or "")[:120],
            )
    con.print(cal_tbl)
    con.print(
        f"[bold]Calibration Accuracy:[/bold] {cal_matched}/{cal_total} checks matched expected PASS/FAIL ground truth.\n"
    )

    # 3. API Usage & Token Summary
    usage = report["api_usage"]
    api_tbl = Table(title="API Provider Usage, Fallbacks & Token Consumption", show_lines=True)
    api_tbl.add_column("Component", style="bold")
    api_tbl.add_column("Primary (Gemini)")
    api_tbl.add_column("Backup (Groq)")
    api_tbl.add_column("Gemini Calls", justify="right", style="cyan")
    api_tbl.add_column("Groq Calls", justify="right", style="magenta")
    api_tbl.add_column("Fallbacks", justify="right", style="yellow")
    api_tbl.add_column("Input Tokens", justify="right")
    api_tbl.add_column("Output Tokens", justify="right")
    api_tbl.add_column("Total Tokens", justify="right", style="bold")

    for role_label, data in (("Refund Agent", usage["agent"]), ("DeepEval Judge", usage["judge"])):
        api_tbl.add_row(
            role_label,
            str(data["primary_model"]),
            str(data["backup_model"]),
            str(data["gemini"]),
            str(data["groq"]),
            str(data["fallbacks"]),
            f"{data['input_tokens']:,}",
            f"{data['output_tokens']:,}",
            f"{data['total_tokens']:,}",
        )
    con.print(api_tbl)


def main():
    run_all_evaluations()


if __name__ == "__main__":
    main()