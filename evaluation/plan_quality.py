import copy
import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval.evaluate import AsyncConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import PlanQualityMetric
from deepeval.test_case import LLMTestCase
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
from task_completion import compact_trace_dict

logger = logging.getLogger(__name__)


class CompactPlanQualityMetric(PlanQualityMetric):
    """PlanQualityMetric wrapper that compacts LangGraph traces (preserving
    planning/reasoning text) and avoids redundant LLM calls when no explicit plan
    exists in the trace (matching DeepEval's documented default behavior)."""

    def _get_prompt(self, method, *, template_class=None, **kwargs):
        return super()._get_prompt(
            method,
            template_class=template_class or "PlanQualityMetric",
            **kwargs,
        )

    def _prepare_compact_case(self, test_case: LLMTestCase) -> tuple[LLMTestCase, bool]:
        if isinstance(getattr(test_case, "_trace_dict", None), dict):
            compact = compact_trace_dict(test_case._trace_dict, include_plans=True)
            has_plan = bool(compact.get("agent_plan_or_reasoning"))
            cloned = copy.copy(test_case)
            cloned._trace_dict = compact
            return cloned, has_plan
        return test_case, False

    def measure(self, test_case: LLMTestCase, *args, **kwargs):
        prepared, has_plan = self._prepare_compact_case(test_case)
        if not has_plan:
            self.score = 1.0
            self.reason = (
                "There were no plans to evaluate within the trace of your agent's execution. "
                "Please check if the agent's planning or reasoning or thinking is stored in any one of the trace attributes."
            )
            self.success = self.is_successful()
            return self.score
        return super().measure(prepared, *args, **kwargs)

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs):
        prepared, has_plan = self._prepare_compact_case(test_case)
        if not has_plan:
            self.score = 1.0
            self.reason = (
                "There were no plans to evaluate within the trace of your agent's execution. "
                "Please check if the agent's planning or reasoning or thinking is stored in any one of the trace attributes."
            )
            self.success = self.is_successful()
            return self.score
        return await super().a_measure(prepared, *args, **kwargs)


def build_metric() -> PlanQualityMetric:
    return CompactPlanQualityMetric(
        threshold=0.8,
        model=eval_model,
        include_reason=True,
        async_mode=False,
    )


metrics = [build_metric()]


def run_calibration_checks() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    print("\n=== Plan Quality Calibration Checks ===")
    for cal in build_calibration_cases():
        expected = cal["expected_verdicts"].get("plan_quality")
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
            logger.error("Stopping Plan Quality run gracefully: %s", exc)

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
        f"\nPlan Quality Summary: total={len(individual) + len(blocked)} | "
        f"PASS={passed} | FAIL={len(individual) - passed} | BLOCKED={len(blocked)} | avg={avg:.4f}"
    )
    cal = run_calibration_checks() if include_calibration_checks else []
    return {
        "metric": "Plan Quality",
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