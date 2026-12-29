import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCallParams
from dotenv import load_dotenv

_ROOT_DIR = Path(__file__).resolve().parents[1]
_AGENT_DIR = str(_ROOT_DIR / "agent")
_EVAL_DIR = str(Path(__file__).resolve().parent)
for _path in (_AGENT_DIR, _EVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from agent import agent
from dataset import build_calibration_cases, dataset, extract_business_tool_calls
from model import eval_model
from models import ProvidersExhaustedError

load_dotenv()
logger = logging.getLogger(__name__)


def build_metric() -> ToolCorrectnessMetric:
    """Strict deterministic tool check: exact tool names, exact order,
    no missing/extra tools, and exact input parameters."""
    return ToolCorrectnessMetric(
        threshold=0.9,
        model=eval_model,
        include_reason=True,
        async_mode=False,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        should_consider_ordering=True,
        should_exact_match=True,
    )


metrics = [build_metric()]


def run_calibration_checks() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    print("\n=== Tool Correctness Calibration Checks ===")
    for cal in build_calibration_cases():
        expected = cal["expected_verdicts"].get("tool_correctness")
        if expected is None:
            continue
        metric = build_metric()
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
        results.append(entry)
        tag = "OK" if entry["matched"] else "MISMATCH"
        print(
            f"  [{tag}] {entry['id']} {entry['name']} | expected={expected} "
            f"actual={actual} | score={score:.2f}"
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
                    tools_called=extract_business_tool_calls(response),
                    expected_tools=golden.expected_tools,
                )
            )
        except ProvidersExhaustedError as exc:
            blocked.append({"input": golden.input, "reason": str(exc)})
            logger.error("Stopping Tool Correctness agent runs gracefully: %s", exc)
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