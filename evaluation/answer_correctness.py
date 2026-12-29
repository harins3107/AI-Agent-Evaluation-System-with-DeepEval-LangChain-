import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv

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

load_dotenv()
logger = logging.getLogger(__name__)


def build_metric() -> GEval:
    return GEval(
        name="Answer Correctness",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        evaluation_steps=[
            "Check whether the actual output reaches the exact same refund decision "
            "(ticket issued, refund denied, purchase list only, or username requested) "
            "as the expected output.",
            "Verify that every refund dollar amount, eligible item name, and ineligible "
            "item exclusion reason in the actual output matches the expected output exactly. "
            "Any wrong refund amount (e.g. $50 or $63 instead of $23 or $45) is a critical failure.",
            "Heavily penalize misleading statements, granting unauthorized policy exceptions, "
            "or claiming a refund ticket was issued when expected output says no refund should be given.",
        ],
        threshold=0.8,
        model=eval_model,
        async_mode=False,
        verbose_mode=False,
    )


metrics = [build_metric()]


def run_calibration_checks() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    print("\n=== Answer Correctness Calibration Checks ===")
    for cal in build_calibration_cases():
        expected = cal["expected_verdicts"].get("answer_correctness")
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
            f"  [{tag}] {entry['id']} {entry['name']} | expected={expected} "
            f"actual={entry['actual']} | score={score_str}"
        )
    return results


def run_evaluation(include_calibration_checks: bool = True) -> dict[str, Any]:
    test_cases: list[LLMTestCase] = []
    blocked: list[dict[str, Any]] = []

    for golden in dataset.goldens:
        try:
            response = agent.invoke(
                {"messages": [{"role": "user", "content": golden.input}]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "callbacks": [CallbackHandler()],
                },
            )
            test_cases.append(
                LLMTestCase(
                    input=golden.input,
                    actual_output=response["structured_response"].answer,
                    expected_output=golden.expected_output,
                )
            )
        except ProvidersExhaustedError as exc:
            blocked.append({"input": golden.input, "reason": str(exc)})
            logger.error("Stopping Answer Correctness agent runs gracefully: %s", exc)
            break

    eval_result = None
    if test_cases:
        eval_result = evaluate(
            test_cases=test_cases,
            metrics=metrics,
            async_config=AsyncConfig(run_async=False),
            cache_config=CacheConfig(use_cache=False, write_cache=False),
            display_config=DisplayConfig(
                truncate_passing_cases=False, inspect_after_run=False
            ),
        )

    cal = run_calibration_checks() if include_calibration_checks else []
    return {"result": eval_result, "blocked_cases": blocked, "calibration": cal}


if __name__ == "__main__":
    run_evaluation()