import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval.evaluate import AsyncConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import StepEfficiencyMetric
from deepeval.metrics.step_efficiency.step_efficiency import StepEfficiencyTemplate
from deepeval.test_run import global_test_run_manager

_ROOT_DIR = Path(__file__).resolve().parents[1]
_AGENT_DIR = str(_ROOT_DIR / "agent")
_EVAL_DIR = str(Path(__file__).resolve().parent)
for _path in (_AGENT_DIR, _EVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from agent import agent
from dataset import build_calibration_cases, dataset
from model import eval_model
from models import ProvidersExhaustedError
from task_completion import _compact_trace_json

logger = logging.getLogger(__name__)


class StrictStepEfficiencyTemplate(StepEfficiencyTemplate):
    """Compacts redundant LangGraph spans and strictly penalizes duplicate or
    unnecessary tool calls."""

    @staticmethod
    def extract_task_from_trace(trace_json: str) -> str:
        compact = _compact_trace_json(trace_json)
        return (
            "Given the following summarized agent execution trace, extract the user's "
            "objective from `user_input`.\n"
            "Return ONLY valid JSON with one key: `task`.\n\n"
            f"trace:\n{compact}\n\nJSON:\n"
        )

    @staticmethod
    def get_execution_efficiency(task: str, trace_json_str: str) -> str:
        compact = _compact_trace_json(trace_json_str)
        return (
            "You are a strict AI evaluation judge measuring Step Efficiency — whether "
            "the agent completed the task using only necessary, non-redundant tool calls.\n\n"
            "EFFICIENCY RULES:\n"
            "1. Inspect `tools_executed_in_order` and `tool_calls` closely.\n"
            "2. For a refund support agent, minimal expected tool sequences are:\n"
            "   - Missing username: 0 tools.\n"
            "   - Invalid username / unpurchased item / non-refund enquiry: 1 tool (`get_user_purchase_history`).\n"
            "   - Ineligible expired or future-dated item: 2 tools (`get_user_purchase_history`, `get_today_date`).\n"
            "   - Eligible refund request (including mixed requests with both eligible and ineligible items): "
            "4 tools (`get_user_purchase_history`, `get_today_date`, `calculate_right_refund` for eligible "
            "item(s) only, `issue_refund_ticket`), each called ONCE. Excluding ineligible items from "
            "`calculate_right_refund` and `issue_refund_ticket` while explaining them in `final_output` "
            "is the expected optimal behavior.\n"
            "3. STRICT PENALTIES:\n"
            "   - Repeated/duplicate calls to the same tool with identical inputs (e.g., calling "
            "`get_user_purchase_history` or `get_today_date` multiple times): score MUST be <= 0.50.\n"
            "   - Calling unnecessary refund/date tools when the username is invalid, missing, "
            "or for a non-refund enquiry: score MUST be <= 0.60.\n"
            "   - Only assign >= 0.85 when every executed tool was necessary and non-redundant.\n\n"
            "Return ONLY valid JSON with keys `score` (float 0.0 to 1.0) and `reason` (string).\n\n"
            f"Task:\n{task}\n\n"
            f"Trace:\n{compact}\n\n"
            "JSON:\n"
        )


def build_metric() -> StepEfficiencyMetric:
    return StepEfficiencyMetric(
        threshold=0.8,
        model=eval_model,
        include_reason=True,
        async_mode=False,
        evaluation_template=StrictStepEfficiencyTemplate,
    )


metrics = [build_metric()]


def run_calibration_checks() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    print("\n=== Step Efficiency Calibration Checks ===")
    for cal in build_calibration_cases():
        expected = cal["expected_verdicts"].get("step_efficiency")
        if expected is None:
            continue
        metric = build_metric()
        try:
            score = metric.measure(cal["test_case"], _show_indicator=False)
            actual = "PASS" if metric.success else "FAIL"
            entry = {
                "id": cal["id"],
                "name": cal["name"],
                "expected": expected,
                "actual": actual,
                "matched": actual == expected,
                "score": float(score),
                "threshold": metric.threshold,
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
                "reason": str(exc),
            }
        results.append(entry)
        tag = "OK" if entry["matched"] else "MISMATCH"
        score_str = f"{entry['score']:.2f}" if entry["score"] is not None else "N/A"
        print(
            f"  [{tag}] {entry['id']} {entry['name']} | expected={expected} actual={entry['actual']} "
            f"| score={score_str} | reason={entry['reason']}"
        )
    return results


def run_evaluation(include_calibration_checks: bool = True) -> dict[str, Any]:
    blocked: list[dict[str, Any]] = []
    blocked_now = False

    for golden in dataset.evals_iterator(
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(truncate_passing_cases=False, inspect_after_run=False),
    ):
        if blocked_now:
            blocked.append({"input": golden.input, "reason": "Providers exhausted."})
            continue
        try:
            agent.invoke(
                {"messages": [{"role": "user", "content": golden.input}]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "callbacks": [CallbackHandler()],
                },
            )
        except ProvidersExhaustedError as exc:
            blocked_now = True
            blocked.append({"input": golden.input, "reason": str(exc)})
            logger.error("Stopping Step Efficiency run gracefully: %s", exc)

    test_run = global_test_run_manager.get_test_run()
    test_cases = list(getattr(test_run, "test_cases", None) or [])
    individual = []
    for idx, tc in enumerate(test_cases, start=1):
        md = (tc.metrics_data or [None])[0]
        if md is None:
            continue
        individual.append(
            {
                "index": idx,
                "input": tc.input,
                "score": float(md.score) if md.score is not None else 0.0,
                "threshold": md.threshold,
                "passed": bool(md.success),
                "reason": md.reason or md.error or "",
            }
        )

    passed = sum(1 for r in individual if r["passed"])
    avg = sum(r["score"] for r in individual) / len(individual) if individual else 0.0
    print(
        f"\nStep Efficiency Summary: total={len(individual) + len(blocked)} | "
        f"PASS={passed} | FAIL={len(individual) - passed} | BLOCKED={len(blocked)} | avg={avg:.4f}"
    )
    cal = run_calibration_checks() if include_calibration_checks else []
    return {
        "metric": "Step Efficiency",
        "total": len(individual) + len(blocked),
        "passed": passed,
        "failed": len(individual) - passed,
        "blocked": len(blocked),
        "average_score": avg,
        "individual_results": individual,
        "blocked_cases": blocked,
        "calibration": cal,
    }


if __name__ == "__main__":
    run_evaluation()