
import asyncio
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional, Type

import groq
import httpx
try:
    import httpx2
    _HTTPX2_RETRYABLE = (
        httpx2.TimeoutException,
        httpx2.ConnectError,
        httpx2.RemoteProtocolError,
    )
except ImportError:
    _HTTPX2_RETRYABLE = ()
from deepeval.models.base_model import DeepEvalBaseLLM
from dotenv import load_dotenv
from google.genai.errors import APIError as GenAIAPIError
from google.genai.errors import ServerError as GenAIServerError
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleAuthenticationError,
    GoogleContextOverflowError,
    GoogleInvalidRequestError,
    GoogleModelNotFoundError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
    GoogleTimeoutError,
)
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

_AGENT_DIR = str(Path(__file__).resolve().parents[1] / "agent")
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

from models import ProvidersExhaustedError

load_dotenv()

logger = logging.getLogger(__name__)

PRIMARY_GEMINI_MODEL = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.5-flash-lite")
BACKUP_GROQ_MODEL = os.getenv("GROQ_EVAL_MODEL", "openai/gpt-oss-20b")

_RETRY_AFTER_RE = re.compile(
    r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)\b", re.IGNORECASE
)

_NON_FALLBACK_ERRORS = (
    GoogleAuthenticationError,
    GooglePermissionDeniedError,
    GoogleInvalidRequestError,
    GoogleModelNotFoundError,
    GoogleContextOverflowError,
    ModelAuthenticationError,
    ModelPermissionDeniedError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ValidationError,
    TypeError,
    ValueError,
    KeyError,
    AttributeError,
    AssertionError,
)

_FALLBACK_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def is_daily_rate_limit(exc: Exception) -> bool:
    """Return True if a rate-limit error indicates daily RPD/TPD exhaustion."""
    msg = str(exc).lower()
    return (
        "requests per day" in msg
        or "tokens per day" in msg
        or "(rpd)" in msg
        or "(tpd)" in msg
        or "generaterequestsperday" in msg
    )


def extract_retry_delay(exc: Exception, attempt: int) -> float:
    """Compute a bounded retry delay (seconds) from headers or error text."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}

    for header in ("retry-after", "x-ratelimit-reset-tokens"):
        raw = headers.get(header)
        if not raw:
            continue
        try:
            return min(max(float(raw) + 1.0, 1.0), 65.0)
        except ValueError:
            match = re.match(r"^(\d+(?:\.\d+)?)(ms|s|m)$", str(raw).strip(), re.I)
            if match:
                val, unit = float(match.group(1)), match.group(2).lower()
                secs = val / 1000.0 if unit == "ms" else (val * 60.0 if unit == "m" else val)
                return min(max(secs + 1.0, 1.0), 65.0)

    match = _RETRY_AFTER_RE.search(str(exc))
    if match:
        val, unit = float(match.group(1)), match.group(2).lower()
        secs = val / 1000.0 if unit == "ms" else (val * 60.0 if unit == "m" else val)
        return min(max(secs + 1.0, 1.0), 65.0)

    return min(2.0 * (2 ** attempt), 65.0)


def _extract_status_code(exc: BaseException) -> Optional[int]:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def is_fallback_eligible_gemini_error(exc: BaseException) -> bool:
    """Return True only for retryable Gemini rate-limit, timeout, connection,
    or temporary server/availability errors — never for auth, schema, or code bugs."""
    if isinstance(exc, _NON_FALLBACK_ERRORS):
        return False

    if isinstance(
        exc,
        (
            GoogleRateLimitError,
            GoogleTimeoutError,
            ModelRateLimitError,
            ModelConnectionError,
            GenAIServerError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            *_HTTPX2_RETRYABLE,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    if isinstance(exc, (GoogleAPIError, GenAIAPIError)):
        code = _extract_status_code(exc)
        if code in _FALLBACK_STATUS_CODES:
            return True
        if code is not None and 400 <= code < 500:
            return False

    msg = str(exc).lower()
    if any(
        token in msg
        for token in (
            "503 unavailable",
            "502 bad gateway",
            "504 gateway",
            "500 internal",
            "resource_exhausted",
            "rate limit",
            "quota exceeded",
            "service unavailable",
            "deadline_exceeded",
            "high demand",
        )
    ):
        return True

    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return is_fallback_eligible_gemini_error(cause)

    return False


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or content-block list) to str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def _extract_token_usage(raw_msg: Any) -> tuple[int, int, int]:
    usage = getattr(raw_msg, "usage_metadata", None) or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
    return in_tok, out_tok, tot_tok


def _unwrap_structured_result(result: Any, schema: Optional[Type[BaseModel]]) -> tuple[Any, Any]:
    """Unwrap include_raw=True structured results into (parsed_or_value, raw_message)."""
    if schema is not None and isinstance(result, dict) and "raw" in result and "parsed" in result:
        if result.get("parsing_error") is not None:
            raise result["parsing_error"]
        return result["parsed"], result["raw"]
    return result, result


def _build_primary_gemini_model() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not set in the environment or .env file."
        )
    return ChatGoogleGenerativeAI(
        model=PRIMARY_GEMINI_MODEL,
        api_key=api_key,
        max_retries=1,
        timeout=30.0,
    )


def _build_backup_groq_model() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set in the environment or .env file."
        )
    return ChatGroq(
        model=BACKUP_GROQ_MODEL,
        api_key=api_key,
        temperature=0,
        reasoning_effort="low",
        max_retries=2,
        timeout=30.0,
        model_kwargs={"include_reasoning": False},
    )


class HybridEvalModel(DeepEvalBaseLLM):
    """DeepEval LLM judge using Google Gemini as primary and Groq GPT-OSS-20B as backup."""

    def __init__(
        self,
        gemini_model: Optional[ChatGoogleGenerativeAI] = None,
        groq_model: Optional[ChatGroq] = None,
        gemini_max_attempts: int = 2,
        groq_max_attempts: int = 4,
    ):
        self._gemini_model = gemini_model or _build_primary_gemini_model()
        self._groq_model = groq_model or _build_backup_groq_model()
        self.gemini_max_attempts = max(1, gemini_max_attempts)
        self.groq_max_attempts = max(1, groq_max_attempts)
        self.min_gemini_interval = 2.5
        self._last_gemini_call_ts = 0.0
        self._gemini_daily_exhausted = False
        self.provider_usage: dict[str, int] = {
            "gemini": 0,
            "groq": 0,
            "fallbacks": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
        self.last_provider: Optional[str] = None
        super().__init__(model=self.get_model_name())

    def reset_usage_stats(self) -> None:
        self.provider_usage = {
            "gemini": 0,
            "groq": 0,
            "fallbacks": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
        self.last_provider = None
        self._gemini_daily_exhausted = False

    def load_model(self):
        return self._gemini_model

    def get_model_name(self) -> str:
        return (
            f"Gemini ({self._gemini_model.model}) "
            f"[backup: Groq ({self._groq_model.model_name})]"
        )

    def supports_structured_outputs(self) -> bool:
        return True

    def supports_json_mode(self) -> bool:
        return True

    def _gemini_runnable(self, schema: Optional[Type[BaseModel]]) -> Any:
        if schema is not None:
            return self._gemini_model.with_structured_output(
                schema, method="json_schema", include_raw=True
            )
        return self._gemini_model

    def _groq_runnables(self, schema: Optional[Type[BaseModel]]) -> list[Any]:
        if schema is not None:
            return [
                self._groq_model.with_structured_output(
                    schema, method="json_schema", strict=True, include_raw=True
                ),
                self._groq_model.with_structured_output(
                    schema, method="json_schema", strict=False, include_raw=True
                ),
                self._groq_model.with_structured_output(
                    schema, method="json_mode", include_raw=True
                ),
            ]
        return [self._groq_model]

    def _record_provider(self, provider: str, raw_msg: Any = None) -> None:
        self.provider_usage[provider] += 1
        self.last_provider = provider
        in_tok, out_tok, tot_tok = _extract_token_usage(raw_msg)
        self.provider_usage["input_tokens"] += in_tok
        self.provider_usage["output_tokens"] += out_tok
        self.provider_usage["total_tokens"] += tot_tok
        if provider == "gemini":
            logger.info(
                "Judge handled by PRIMARY Google Gemini (%s) | tokens: in=%d out=%d total=%d",
                self._gemini_model.model,
                in_tok,
                out_tok,
                tot_tok,
            )
        else:
            logger.info(
                "Judge handled by BACKUP Groq (%s) | tokens: in=%d out=%d total=%d",
                self._groq_model.model_name,
                in_tok,
                out_tok,
                tot_tok,
            )

    def _pace_gemini(self) -> None:
        if self.min_gemini_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_gemini_call_ts
        if self._last_gemini_call_ts > 0 and elapsed < self.min_gemini_interval:
            time.sleep(self.min_gemini_interval - elapsed)
        self._last_gemini_call_ts = time.monotonic()

    def _invoke_gemini(self, prompt: str, schema: Optional[Type[BaseModel]]) -> Any:
        runnable = self._gemini_runnable(schema)
        for attempt in range(self.gemini_max_attempts):
            self._pace_gemini()
            try:
                raw_result = runnable.invoke(prompt)
                parsed, raw_msg = _unwrap_structured_result(raw_result, schema)
                self._record_provider("gemini", raw_msg)
                return parsed if schema is not None else _extract_text_content(parsed.content)
            except Exception as exc:
                if not is_fallback_eligible_gemini_error(exc):
                    raise
                if is_daily_rate_limit(exc) or attempt == self.gemini_max_attempts - 1:
                    raise
                delay = min(extract_retry_delay(exc, attempt), 5.0)
                logger.warning(
                    "Primary provider Gemini (%s) encountered retryable error (%s); "
                    "retrying once in %.1fs before backup failover.",
                    self._gemini_model.model,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)

    async def _ainvoke_gemini(
        self, prompt: str, schema: Optional[Type[BaseModel]]
    ) -> Any:
        runnable = self._gemini_runnable(schema)
        for attempt in range(self.gemini_max_attempts):
            try:
                raw_result = await runnable.ainvoke(prompt)
                parsed, raw_msg = _unwrap_structured_result(raw_result, schema)
                self._record_provider("gemini", raw_msg)
                return parsed if schema is not None else _extract_text_content(parsed.content)
            except Exception as exc:
                if not is_fallback_eligible_gemini_error(exc):
                    raise
                if is_daily_rate_limit(exc) or attempt == self.gemini_max_attempts - 1:
                    raise
                delay = min(extract_retry_delay(exc, attempt), 5.0)
                logger.warning(
                    "Primary provider Gemini (%s) async retryable error (%s); "
                    "retrying once in %.1fs before backup failover.",
                    self._gemini_model.model,
                    type(exc).__name__,
                    delay,
                )
                await asyncio.sleep(delay)

    def _invoke_groq_runnable(self, runnable: Any, prompt: str) -> Any:
        for attempt in range(self.groq_max_attempts):
            try:
                return runnable.invoke(prompt)
            except groq.RateLimitError as exc:
                if is_daily_rate_limit(exc) or attempt == self.groq_max_attempts - 1:
                    raise ProvidersExhaustedError(
                        f"Both Gemini ({self._gemini_model.model}) and Groq "
                        f"({self._groq_model.model_name}) reached rate/quota limits."
                    ) from exc
                delay = extract_retry_delay(exc, attempt)
                logger.warning(
                    "Backup provider Groq rate limit reached; retrying in %.1fs (attempt %d/%d).",
                    delay,
                    attempt + 1,
                    self.groq_max_attempts,
                )
                time.sleep(delay)
            except (
                groq.APITimeoutError,
                groq.APIConnectionError,
                groq.InternalServerError,
            ) as exc:
                if attempt == self.groq_max_attempts - 1:
                    raise ProvidersExhaustedError(
                        f"Both Gemini ({self._gemini_model.model}) and Groq "
                        f"({self._groq_model.model_name}) are unavailable."
                    ) from exc
                delay = min(2.0 * (2 ** attempt), 30.0)
                logger.warning(
                    "Backup provider Groq transient error (%s); retrying in %.1fs (attempt %d/%d).",
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    self.groq_max_attempts,
                )
                time.sleep(delay)
            except groq.APIStatusError as exc:
                if exc.status_code == 413:
                    raise RuntimeError(
                        f"Backup provider Groq exceeded TPM/payload limit (HTTP 413) for "
                        f"prompt of {len(prompt)} characters."
                    ) from exc
                raise

    async def _ainvoke_groq_runnable(self, runnable: Any, prompt: str) -> Any:
        for attempt in range(self.groq_max_attempts):
            try:
                return await runnable.ainvoke(prompt)
            except groq.RateLimitError as exc:
                if is_daily_rate_limit(exc) or attempt == self.groq_max_attempts - 1:
                    raise ProvidersExhaustedError(
                        f"Both Gemini ({self._gemini_model.model}) and Groq "
                        f"({self._groq_model.model_name}) reached rate/quota limits."
                    ) from exc
                delay = extract_retry_delay(exc, attempt)
                logger.warning(
                    "Backup provider Groq async rate limit reached; retrying in %.1fs (attempt %d/%d).",
                    delay,
                    attempt + 1,
                    self.groq_max_attempts,
                )
                await asyncio.sleep(delay)
            except (
                groq.APITimeoutError,
                groq.APIConnectionError,
                groq.InternalServerError,
            ) as exc:
                if attempt == self.groq_max_attempts - 1:
                    raise ProvidersExhaustedError(
                        f"Both Gemini ({self._gemini_model.model}) and Groq "
                        f"({self._groq_model.model_name}) are unavailable."
                    ) from exc
                delay = min(2.0 * (2 ** attempt), 30.0)
                logger.warning(
                    "Backup provider Groq async transient error (%s); retrying in %.1fs (attempt %d/%d).",
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    self.groq_max_attempts,
                )
                await asyncio.sleep(delay)
            except groq.APIStatusError as exc:
                if exc.status_code == 413:
                    raise RuntimeError(
                        f"Backup provider Groq exceeded TPM/payload limit (HTTP 413) for "
                        f"prompt of {len(prompt)} characters."
                    ) from exc
                raise

    def _invoke_groq(self, prompt: str, schema: Optional[Type[BaseModel]]) -> Any:
        runnables = self._groq_runnables(schema)
        last_error: Optional[Exception] = None
        for runnable in runnables:
            try:
                raw_result = self._invoke_groq_runnable(runnable, prompt)
                parsed, raw_msg = _unwrap_structured_result(raw_result, schema)
                self._record_provider("groq", raw_msg)
                return parsed if schema is not None else _extract_text_content(parsed.content)
            except groq.BadRequestError as exc:
                if schema is not None:
                    last_error = exc
                    continue
                raise
        if last_error is not None:
            raise last_error

    async def _ainvoke_groq(
        self, prompt: str, schema: Optional[Type[BaseModel]]
    ) -> Any:
        runnables = self._groq_runnables(schema)
        last_error: Optional[Exception] = None
        for runnable in runnables:
            try:
                raw_result = await self._ainvoke_groq_runnable(runnable, prompt)
                parsed, raw_msg = _unwrap_structured_result(raw_result, schema)
                self._record_provider("groq", raw_msg)
                return parsed if schema is not None else _extract_text_content(parsed.content)
            except groq.BadRequestError as exc:
                if schema is not None:
                    last_error = exc
                    continue
                raise
        if last_error is not None:
            raise last_error

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        if self._gemini_daily_exhausted:
            self.provider_usage["fallbacks"] += 1
            return self._invoke_groq(prompt, schema)
        try:
            return self._invoke_gemini(prompt, schema)
        except Exception as exc:
            if not is_fallback_eligible_gemini_error(exc):
                raise
            if is_daily_rate_limit(exc):
                self._gemini_daily_exhausted = True
                logger.warning(
                    "Primary provider Google Gemini (%s) reached daily quota; "
                    "routing subsequent judge calls directly to backup Groq (%s).",
                    self._gemini_model.model,
                    self._groq_model.model_name,
                )
            self.provider_usage["fallbacks"] += 1
            logger.warning(
                "Primary provider Google Gemini (%s) unavailable (%s, status=%s); "
                "falling back to backup provider Groq (%s).",
                self._gemini_model.model,
                type(exc).__name__,
                _extract_status_code(exc),
                self._groq_model.model_name,
            )
            try:
                return self._invoke_groq(prompt, schema)
            except ProvidersExhaustedError:
                # If Gemini only hit a transient/RPM error (not daily quota), wait for window refresh
                if not is_daily_rate_limit(exc):
                    for wait_s in (15.0, 30.0):
                        logger.warning(
                            "Backup Groq exhausted while Gemini hit transient/RPM limit; "
                            "waiting %.1fs before retrying primary Gemini.",
                            wait_s,
                        )
                        time.sleep(wait_s)
                        try:
                            return self._invoke_gemini(prompt, schema)
                        except Exception as retry_exc:
                            if not is_fallback_eligible_gemini_error(retry_exc):
                                raise
                            if is_daily_rate_limit(retry_exc):
                                break
                    raise ProvidersExhaustedError(
                        f"Both Gemini ({self._gemini_model.model}) and Groq "
                        f"({self._groq_model.model_name}) remain rate-limited or unavailable."
                    ) from exc
                raise

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        if self._gemini_daily_exhausted:
            self.provider_usage["fallbacks"] += 1
            return await self._ainvoke_groq(prompt, schema)
        try:
            return await self._ainvoke_gemini(prompt, schema)
        except Exception as exc:
            if not is_fallback_eligible_gemini_error(exc):
                raise
            if is_daily_rate_limit(exc):
                self._gemini_daily_exhausted = True
                logger.warning(
                    "Primary provider Google Gemini (%s) reached daily quota; "
                    "routing subsequent async judge calls directly to backup Groq (%s).",
                    self._gemini_model.model,
                    self._groq_model.model_name,
                )
            self.provider_usage["fallbacks"] += 1
            logger.warning(
                "Primary provider Google Gemini (%s) async unavailable (%s, status=%s); "
                "falling back to backup provider Groq (%s).",
                self._gemini_model.model,
                type(exc).__name__,
                _extract_status_code(exc),
                self._groq_model.model_name,
            )
            try:
                return await self._ainvoke_groq(prompt, schema)
            except ProvidersExhaustedError:
                if not is_daily_rate_limit(exc):
                    wait_s = min(max(extract_retry_delay(exc, 2), 20.0), 45.0)
                    logger.warning(
                        "Backup Groq exhausted (async) while Gemini hit per-minute RPM/transient limit; "
                        "waiting %.1fs for Gemini RPM window refresh before retrying primary.",
                        wait_s,
                    )
                    await asyncio.sleep(wait_s)
                    try:
                        return await self._ainvoke_gemini(prompt, schema)
                    except Exception as retry_exc:
                        if is_fallback_eligible_gemini_error(retry_exc):
                            raise ProvidersExhaustedError(
                                f"Both Gemini ({self._gemini_model.model}) and Groq "
                                f"({self._groq_model.model_name}) remain rate-limited or unavailable."
                            ) from retry_exc
                        raise
                raise


# Preserve backwards-compatible alias
GroqEvalModel = HybridEvalModel

eval_model = HybridEvalModel()
