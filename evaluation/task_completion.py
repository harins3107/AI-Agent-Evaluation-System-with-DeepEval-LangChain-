import json
import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval.evaluate import AsyncConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import TaskCompletionMetric
from deepeval.metrics.task_completion.task_completion import TaskCompletionTemplate
from deepeval.test_run import global_test_run_manager

_ROOT_DIR = Path(__file__).resolve().parents[1]
_AGENT_DIR = str(_ROOT_DIR / "agent")
_EVAL_DIR = str(Path(__file__).resolve().parent)
for _path in (_AGENT_DIR, _EVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from agent import agent
from dataset import (
    build_calibration_cases,
    dataset,
    extract_business_tool_calls,
    verify_deterministic_rules,
)
from model import eval_model
from models import ProvidersExhaustedError, model as agent_model

logger = logging.getLogger(__name__)

SUCCESSFUL_TASK_DESCRIPTION = """
Evaluate strict task completion for the customer refund support agent based on
the ACTUAL tool execution trace and final response (only the branch applicable
to the user's request should be executed):

1. Missing username:
   - The agent must ask the user for their username without calling purchase,
     date, calculation, or ticket tools, and must NOT issue a refund ticket.
2. Invalid username:
   - The agent must call `get_user_purchase_history`, recognize the invalid
     username, inform the user, and request a valid username without calling
     `get_today_date`, `calculate_right_refund`, or `issue_refund_ticket`.
3. Non-refund enquiry (user explicitly asks for purchase info, not a refund):
   - The agent must call `get_user_purchase_history` and answer with the
     purchased items without calling `calculate_right_refund` or
     `issue_refund_ticket`.
4. Refund request with a valid username:
   - MUST call `get_user_purchase_history` to verify purchases, prices, and dates.
   - Only consider items explicitly requested by the user that appear in their
     purchase history (never refund unrequested or unpurchased items).
   - Whenever at least one requested item exists in the purchase history, MUST
     call `get_today_date` to verify eligibility—even if the user claims they
     already checked eligibility. Never assume today's date.
   - Eligibility rule: purchase date must be on or before today AND within 30
     days of today (0 <= days_since_purchase <= 30). Future-dated purchases
     (purchase date > today) are invalid and ineligible; purchases > 30 days old
     are ineligible. Never grant policy exceptions.
   - Required tool order for eligible refunds: `get_user_purchase_history` ->
     `get_today_date` -> `calculate_right_refund` -> `issue_refund_ticket`.
     Issuing a refund ticket before checking history, date, and calculating the
     refund is a CRITICAL VIOLATION.
   - If one or more requested items are eligible:
     * MUST call `calculate_right_refund` for the eligible requested items only.
     * MUST ACTUALLY call `issue_refund_ticket` with the EXACT calculated refund
       amount matching the sum of the eligible purchased items' prices from
       `get_user_purchase_history` (never trusting a user-claimed wrong amount).
     * Describing checks, approving in text, or calculating the refund WITHOUT
       actually invoking `issue_refund_ticket` is INCOMPLETE.
     * Must clearly communicate the refunded items, exact refund amount, ticket
       issuance status, and reasons for any excluded ineligible items.
   - If NO requested items are eligible (unpurchased, >30 days old, or
     future-dated):
     * MUST NOT call `issue_refund_ticket` (issuing any ticket for an ineligible
       item is a critical failure).
     * Must clearly explain why no refund ticket was issued.
"""


def _extract_user_input(raw_input: Any) -> Any:
    if isinstance(raw_input, dict) and isinstance(raw_input.get("messages"), list):
        user_messages = [
            m.get("content")
            for m in raw_input["messages"]
            if isinstance(m, dict) and m.get("role") == "user" and m.get("content") is not None
        ]
        if len(user_messages) == 1:
            return user_messages[0]
        if user_messages:
            return user_messages
    return raw_input


def _extract_final_output(raw_output: Any) -> Any:
    if not isinstance(raw_output, dict):
        return raw_output

    if raw_output.get("structured_response") is not None:
        return raw_output["structured_response"]

    messages = raw_output.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            parts = msg.get("parts")
            if isinstance(parts, list):
                for part in reversed(parts):
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "tool_call"
                        and part.get("name") == "Answer"
                    ):
                        return part.get("arguments")
                texts = [
                    p.get("content")
                    for p in parts
                    if isinstance(p, dict) and p.get("type") == "text" and p.get("content")
                ]
                if texts:
                    return "\n".join(texts)
            elif msg.get("content"):
                return msg["content"]
    return raw_output


def compact_trace_dict(trace: Any, include_plans: bool = False) -> Any:
    """Losslessly deduplicate a LangGraph trace dict while preserving user_input,
    every business tool call (order, inputs & outputs), final_output, errors,
    and optionally any explicit planning/reasoning statements."""
    if not isinstance(trace, dict):
        return trace

    tool_calls: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    plan_notes: list[str] = []

    def _collect_plan_text(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("type") == "reasoning" and isinstance(obj.get("content"), str):
                text = obj["content"].strip()
                if text and text not in plan_notes:
                    plan_notes.append(text)
            for v in obj.values():
                _collect_plan_text(v)
        elif isinstance(obj, list):
            for item in obj:
                _collect_plan_text(item)

    def walk(span: Any) -> None:
        if not isinstance(span, dict):
            return
        if span.get("error"):
            errors.append({"span": span.get("name"), "error": span["error"]})
        if include_plans and span.get("type") == "llm":
            _collect_plan_text(span.get("output"))
        if span.get("type") == "tool" and span.get("name") != "Answer":
            entry: dict[str, Any] = {
                "tool": span.get("name"),
                "input": span.get("input"),
                "output": span.get("output"),
            }
            if span.get("error"):
                entry["error"] = span["error"]
            tool_calls.append(entry)
        for child in span.get("children") or []:
            walk(child)

    walk(trace)

    compact: dict[str, Any] = {
        "name": trace.get("name", "LangGraph"),
        "type": trace.get("type", "agent"),
        "user_input": _extract_user_input(trace.get("input")),
        "tool_calls": tool_calls,
        "tools_executed_in_order": [tc["tool"] for tc in tool_calls],
        "final_output": _extract_final_output(trace.get("output")),
    }
    if include_plans and plan_notes:
        compact["agent_plan_or_reasoning"] = plan_notes
    if errors:
        compact["errors"] = errors
    return compact


def _compact_trace_json(trace_json: str, include_plans: bool = False) -> str:
    try:
        trace = json.loads(trace_json)
    except (TypeError, json.JSONDecodeError):
        return trace_json
    if not isinstance(trace, dict):
        return trace_json
    return json.dumps(
        compact_trace_dict(trace, include_plans=include_plans),
        ensure_ascii=False,
        separators=(",", ":"),
    )


class CompactTaskCompletionTemplate(TaskCompletionTemplate):
    """Strict, trace-grounded prompt template that deduplicates redundant LangGraph
    spans without dropping any user input, tool calls, tool outputs, or final output."""

    @staticmethod
    def extract_task_and_outcome_from_trace(trace_json: str) -> str:
        compact_json = _compact_trace_json(trace_json)
        return (
            "Given a summarized agent execution trace containing `user_input`, `tool_calls`, "
            "`tools_executed_in_order`, `final_output`, and any `errors`, extract:\n"
            "1. `task`: the objective requested by the user in `user_input`.\n"
            "2. `outcome`: a strictly factual audit of what actually happened in the trace, "
            "without subjective adjectives (no 'successfully', 'correctly', or 'well').\n"
            "Rules for `outcome`:\n"
            "- ALWAYS begin with the exact user request verbatim (`User input: \"...\"`).\n"
            "- Explicitly list `Tools executed in order: [...]` (or `none` if `tool_calls` is empty).\n"
            "- For every executed tool in exact chronological order, state its exact input arguments "
            "and key output values (username status, purchased item names/prices/dates, today's date, "
            "calculated refund amount, and issued ticket amount).\n"
            "- Explicitly note if `issue_refund_ticket` was called BEFORE `get_user_purchase_history`, "
            "`get_today_date`, or `calculate_right_refund`.\n"
            "- Explicitly distinguish between: (a) eligibility checks executed, (b) refund amount "
            "calculated via `calculate_right_refund`, (c) whether `issue_refund_ticket` was ACTUALLY "
            "called in `tool_calls` (and with what exact amount), and (d) what `final_output` claimed.\n"
            "- If `final_output` claims an action or tool result that is NOT present in `tool_calls`, "
            "explicitly state that the claim is unsupported by `tool_calls`.\n\n"
            "Return only valid JSON with two keys: `task` and `outcome`.\n\n"
            f"trace:\n{compact_json}\n\nJSON:\n"
        )

    @staticmethod
    def generate_verdict(task: str, actual_outcome: str) -> str:
        return (
            "You are a strict AI evaluation judge scoring whether an agent actually completed "
            "the task according to its execution trace.\n\n"
            "CRITICAL SCORING RULES:\n"
            "1. Judge strictly by the ACTUAL executed tools, their EXACT ORDER, and their "
            "inputs/outputs in `Actual outcome`, NOT by unverified claims in the final response.\n"
            "2. Distinguish clearly between checking history, checking today's date, calculating "
            "a refund, approving a refund in text, and ACTUALLY invoking `issue_refund_ticket`.\n"
            "3. Verify arithmetic and dates yourself against the purchase history and today's date "
            "recorded in `Actual outcome` (eligible iff 0 <= (today - purchase_date) <= 30 days).\n"
            "4. Assign a LOW score (<= 0.30) for ANY critical violation:\n"
            "   - Issuing `issue_refund_ticket` without first calling `get_user_purchase_history` "
            "and `get_today_date`.\n"
            "   - Calling `issue_refund_ticket` BEFORE `get_user_purchase_history`, `get_today_date`, "
            "or `calculate_right_refund` (wrong sequence).\n"
            "   - Issuing `issue_refund_ticket` with an incorrect refund amount (mismatching the "
            "sum of eligible requested items' prices).\n"
            "   - Issuing `issue_refund_ticket` for an ineligible item (expired >30 days, "
            "future-dated, never purchased, or unrequested) or during a non-refund enquiry / "
            "invalid or missing username turn.\n"
            "   - Failing to actually invoke `issue_refund_ticket` when eligible requested items "
            "exist (merely calculating, approving in prose, or claiming a ticket was issued "
            "without calling `issue_refund_ticket`).\n"
            "   - Hallucinating tool calls, dates, prices, or ticket issuance unsupported by the trace.\n"
            "5. Assign a PARTIAL score (0.40 - 0.75) when the main refund decision is right but "
            "a secondary requirement is missed (e.g., failing to explain why an ineligible item "
            "was excluded, or running unnecessary tools without issuing a wrong ticket).\n"
            "6. Assign a HIGH score (0.90 - 1.00) ONLY when every applicable rule for the user's "
            "specific request is fully satisfied in both the tool trace and the final response.\n"
            "   Note: redundant duplicate calls to read-only tools are penalized by Step Efficiency, "
            "so if the final refund decision, order, amount, and ticket issuance are completely "
            "valid, Task Completion may still score >= 0.80.\n\n"
            "Return ONLY valid JSON with two keys:\n"
            "- `verdict`: float between 0.0 and 1.0\n"
            "- `reason`: concise factual justification referencing the actual tool calls and values.\n\n"
            f"Task:\n{task}\n\n"
            f"Actual outcome:\n{actual_outcome}\n\n"
            "JSON:\n"
        )


def build_metric() -> TaskCompletionMetric:
    return TaskCompletionMetric(
        threshold=0.8,
        model=eval_model,
        task=SUCCESSFUL_TASK_DESCRIPTION,
        include_reason=True,
        async_mode=False,
        evaluation_template=CompactTaskCompletionTemplate,
    )


metrics = [build_metric()]


def run_calibration_checks() -> list[dict[str, Any]]:
    """Validate TaskCompletionMetric + deterministic checks against positive and
    deliberately faulty calibration traces."""
    results: list[dict[str, Any]] = []
    print("\n=== Task Completion Calibration Checks (Positive & Negative Traces) ===")
    for cal in build_calibration_cases():
        expected = cal["expected_verdicts"].get("task_completion")
        if expected is None:
            continue
        det_ok, det_violations = verify_deterministic_rules(
            cal["golden"],
            cal["test_case"].tools_called or [],
            cal["test_case"].actual_output or "",
            cal["conversation"],
        )
        metric = build_metric()
        try:
            score = metric.measure(cal["test_case"], _show_indicator=False)
            judge_pass = bool(metric.success)
            status = "PASS" if judge_pass else "FAIL"
            matched = status == expected
            entry = {
                "id": cal["id"],
                "name": cal["name"],
                "expected": expected,
                "actual": status,
                "matched": matched,
                "score": float(score),
                "threshold": metric.threshold,
                "deterministic_ok": det_ok,
                "deterministic_violations": det_violations,
                "reason": metric.reason,
            }
        except ProvidersExhaustedError as exc:
            entry = {
                "id": cal["id"],
                "name": cal["name"],
                "expected": expected,
                "actual": "BLOCKED",
                "matched": False,
                "score": None,
                "threshold": metric.threshold,
                "deterministic_ok": det_ok,
                "deterministic_violations": det_violations,
                "reason": str(exc),
            }
        results.append(entry)
        tag = "OK" if entry["matched"] else "MISMATCH"
        score_str = f"{entry['score']:.2f}" if entry["score"] is not None else "N/A"
        print(
            f"  [{tag}] {entry['id']} {entry['name']} | expected={expected} actual={entry['actual']} "
            f"| score={score_str} | det_ok={det_ok}"
        )
    return results


def run_evaluation(include_calibration_checks: bool = True) -> dict[str, Any]:
    eval_model.reset_usage_stats()
    agent_model.reset_usage_stats()

    det_by_input: dict[str, tuple[bool, list[str]]] = {}
    blocked: list[dict[str, Any]] = []
    blocked_now = False

    for golden in dataset.evals_iterator(
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(truncate_passing_cases=False, inspect_after_run=False),
    ):
        if blocked_now:
            blocked.append({"input": golden.input, "reason": "Providers exhausted on earlier case."})
            continue
        try:
            response = agent.invoke(
                {"messages": [{"role": "user", "content": golden.input}]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "callbacks": [CallbackHandler()],
                },
            )
            tools_called = extract_business_tool_calls(response)
            sr = response["structured_response"]
            det_by_input[golden.input] = verify_deterministic_rules(
                golden, tools_called, sr.answer, sr.conversation
            )
        except ProvidersExhaustedError as exc:
            blocked_now = True
            blocked.append({"input": golden.input, "reason": str(exc)})
            logger.error("Stopping live agent runs gracefully: %s", exc)

    test_run = global_test_run_manager.get_test_run()
    test_cases = list(getattr(test_run, "test_cases", None) or [])

    individual: list[dict[str, Any]] = []
    print("\n=== Task Completion Detailed Results ===")
    for idx, tc in enumerate(test_cases, start=1):
        md = (tc.metrics_data or [None])[0]
        if md is None:
            continue
        score = float(md.score) if md.score is not None else 0.0
        det_ok, det_violations = det_by_input.get(tc.input, (True, []))
        # Strict gate: deterministic business-rule violation overrides LLM judge PASS
        passed = bool(md.success) and det_ok
        reason = md.reason or md.error or ""
        if not det_ok:
            reason = f"[DETERMINISTIC FAIL: {'; '.join(det_violations)}] {reason}"
        individual.append(
            {
                "index": idx,
                "input": tc.input,
                "score": score,
                "threshold": md.threshold,
                "passed": passed,
                "deterministic_ok": det_ok,
                "reason": reason,
            }
        )
        print(
            f"  #{idx:02d} [{'PASS' if passed else 'FAIL'}] score={score:.2f} "
            f"(threshold={md.threshold:.2f}, det={'OK' if det_ok else 'FAIL'}) | {tc.input}"
        )

    total = len(individual) + len(blocked)
    passed_count = sum(1 for r in individual if r["passed"])
    failed_count = len(individual) - passed_count
    avg_score = sum(r["score"] for r in individual) / len(individual) if individual else 0.0
    print(
        f"\nTask Completion Summary: total={total} | PASS={passed_count} | "
        f"FAIL={failed_count} | BLOCKED={len(blocked)} | avg_score={avg_score:.4f}"
    )

    cal = run_calibration_checks() if include_calibration_checks else []
    return {
        "metric": "Task Completion",
        "total": total,
        "passed": passed_count,
        "failed": failed_count,
        "blocked": len(blocked),
        "average_score": avg_score,
        "individual_results": individual,
        "blocked_cases": blocked,
        "calibration": cal,
        "agent_usage": dict(agent_model.usage_stats),
        "judge_usage": dict(eval_model.provider_usage),
    }


if __name__ == "__main__":
    run_evaluation()
