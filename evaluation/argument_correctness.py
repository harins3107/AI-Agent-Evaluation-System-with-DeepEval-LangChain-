import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import ArgumentCorrectnessMetric
from deepeval.metrics.argument_correctness.argument_correctness import (
    ArgumentCorrectnessTemplate,
)
from deepeval.test_case import LLMTestCase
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


class StrictArgumentCorrectnessTemplate(ArgumentCorrectnessTemplate):
    """Handles zero-argument tools (like `get_today_date` with `{}`) accurately
    while strictly failing missing, wrong, or mismatched tool arguments."""

    @staticmethod
    def generate_verdicts(input: str, stringified_tools_called: str) -> str:
        return (
            "For each tool call in the provided list, determine whether its `input_parameters` "
            "accurately and relevantly match the user `Input` and the tool's documented schema.\n\n"
            "STRICT RULES:\n"
            "1. Return a JSON object with key `verdicts`, containing one `{verdict, reason}` object "
            "per tool call in the exact same order (length MUST equal the number of tool calls).\n"
            "2. `verdict` MUST be strictly `'yes'` or `'no'`.\n"
            "3. Zero-argument tools: If a tool explicitly takes no arguments by design (such as "
            "`get_today_date` with `input_parameters={}`), answer `'yes'` when `input_parameters` is `{}`.\n"
            "4. Derived parameters from prior tool outputs: Tool calls execute sequentially. "
            "When `calculate_right_refund` filters to ONLY eligible requested items (excluding "
            "expired >30-day or future-dated items shown in `get_user_purchase_history` / `get_today_date`), "
            "passing only the eligible item(s) is CORRECT (`'yes'`). Likewise, when `issue_refund_ticket` "
            "passes the exact `refund_amount` returned in `calculate_right_refund`'s output (even if the "
            "user claimed a different inflated dollar amount in `Input`), that is CORRECT (`'yes'`).\n"
            "5. Lookup outcome vs. argument correctness: Evaluate ONLY whether the `input_parameters` "
            "passed to the tool accurately match the user `Input` (or prior tool outputs), NOT whether "
            "the lookup succeeded or found the requested item. For `get_user_purchase_history(user=...)`, "
            "`user` is the ONLY parameter: if `user` matches the exact username stated in `Input` "
            "(e.g. `user='user999'` or `user='user126'`), the verdict MUST be `'yes'` even if the tool "
            "output says 'User not found!' or does not list the requested item.\n"
            "6. Parameterized tools (`get_user_purchase_history`, `calculate_right_refund`, "
            "`issue_refund_ticket`, etc.): Answer `'no'` with a concise `reason` if any required "
            "parameter is missing, uses a different username than `Input`, wrong/unpurchased item name "
            "passed to `calculate_right_refund`, or a wrong/unsupported refund amount that contradicts "
            "the purchase history or calculation output.\n"
            "7. Provide `reason` ONLY when `verdict` is `'no'`.\n\n"
            "Return ONLY valid JSON with key `verdicts`.\n\n"
            f"Input:\n{input}\n\n"
            f"Tool Calls:\n{stringified_tools_called}\n\n"
            "JSON:\n"
        )


def build_metric() -> ArgumentCorrectnessMetric:
    return ArgumentCorrectnessMetric(
        threshold=0.8,
        model=eval_model,
        include_reason=True,
        async_mode=False,
        evaluation_template=StrictArgumentCorrectnessTemplate,
    )


metrics = [build_metric()]


def run_calibration_checks() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    print("\n=== Argument Correctness Calibration Checks ===")
    for cal in build_calibration_cases():
        expected = cal["expected_verdicts"].get("argument_correctness")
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
                    tools_called=extract_business_tool_calls(response),
                )
            )
        except ProvidersExhaustedError as exc:
            blocked.append({"input": golden.input, "reason": str(exc)})
            logger.error("Stopping Argument Correctness agent runs gracefully: %s", exc)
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