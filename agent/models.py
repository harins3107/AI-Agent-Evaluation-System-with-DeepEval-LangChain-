import asyncio
import logging
import os
import time
from typing import Any, Optional, Sequence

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
from dotenv import load_dotenv
from google.genai.errors import APIError as GenAIAPIError
from google.genai.errors import ServerError as GenAIServerError
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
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
from pydantic import ConfigDict, Field, PrivateAttr, ValidationError

load_dotenv()

logger = logging.getLogger(__name__)

PRIMARY_AGENT_GEMINI_MODEL = os.getenv("GEMINI_AGENT_MODEL", "gemini-3.1-flash-lite")
BACKUP_AGENT_GROQ_MODEL = os.getenv("GROQ_AGENT_MODEL", "qwen/qwen3.8-27b")
SECONDARY_AGENT_GROQ_MODEL = os.getenv("GROQ_AGENT_SECONDARY_MODEL", "openai/gpt-oss-20b")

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


class ProvidersExhaustedError(RuntimeError):
    """Raised when both primary (Gemini) and backup (Groq) providers hit rate/quota limits."""


def _extract_status_code(exc: BaseException) -> Optional[int]:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    return status if isinstance(status, int) else None


def _is_daily_limit(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "requests per day" in msg
        or "tokens per day" in msg
        or "(rpd)" in msg
        or "(tpd)" in msg
        or "generaterequestsperday" in msg
    )


def _is_retryable_provider_error(exc: BaseException) -> bool:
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
            groq.RateLimitError,
            groq.APITimeoutError,
            groq.APIConnectionError,
            groq.InternalServerError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            *_HTTPX2_RETRYABLE,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    if isinstance(exc, (GoogleAPIError, GenAIAPIError, groq.APIStatusError)):
        code = _extract_status_code(exc)
        if code in _FALLBACK_STATUS_CODES:
            return True
        if code is not None and 400 <= code < 500:
            return False

    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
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
        return _is_retryable_provider_error(cause)
    return False


class ReliableChatGroq(ChatGroq):
    """ChatGroq wrapper that retries intermittent Groq tool_use_failed errors
    and optionally falls back to a secondary Groq model on daily RPD exhaustion."""

    tool_call_retries: int = 3
    daily_limit_fallback_model: str | None = None
    _daily_limit_active: bool = PrivateAttr(default=False)

    def _fallback_kwargs(self, kwargs: dict) -> dict:
        extra = {**kwargs, "model": self.daily_limit_fallback_model}
        if self.daily_limit_fallback_model and "gpt-oss" in self.daily_limit_fallback_model:
            extra["reasoning_effort"] = "low"
            extra["include_reasoning"] = False
        return extra

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        active_kwargs = self._fallback_kwargs(kwargs) if self._daily_limit_active else kwargs
        attempt = 0
        while attempt < self.tool_call_retries:
            call_kwargs = (
                {**active_kwargs, "temperature": min(0.1 * attempt, 0.3)}
                if attempt > 0
                else active_kwargs
            )
            try:
                return super()._generate(
                    messages, stop=stop, run_manager=run_manager, **call_kwargs
                )
            except groq.RateLimitError as exc:
                if (
                    self.daily_limit_fallback_model
                    and not self._daily_limit_active
                    and _is_daily_limit(exc)
                ):
                    self._daily_limit_active = True
                    logger.warning(
                        "Backup Groq model (%s) hit daily quota; switching to secondary Groq (%s).",
                        self.model_name,
                        self.daily_limit_fallback_model,
                    )
                    active_kwargs = self._fallback_kwargs(kwargs)
                    attempt = 0
                    continue
                raise
            except groq.BadRequestError as exc:
                if "tool_use_failed" in str(exc) and attempt < self.tool_call_retries - 1:
                    logger.warning(
                        "Groq tool_use_failed; retrying step (%d/%d).",
                        attempt + 1,
                        self.tool_call_retries,
                    )
                    attempt += 1
                    continue
                raise

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        active_kwargs = self._fallback_kwargs(kwargs) if self._daily_limit_active else kwargs
        attempt = 0
        while attempt < self.tool_call_retries:
            call_kwargs = (
                {**active_kwargs, "temperature": min(0.1 * attempt, 0.3)}
                if attempt > 0
                else active_kwargs
            )
            try:
                return await super()._agenerate(
                    messages, stop=stop, run_manager=run_manager, **call_kwargs
                )
            except groq.RateLimitError as exc:
                if (
                    self.daily_limit_fallback_model
                    and not self._daily_limit_active
                    and _is_daily_limit(exc)
                ):
                    self._daily_limit_active = True
                    logger.warning(
                        "Backup Groq model (%s) hit daily quota (async); switching to secondary Groq (%s).",
                        self.model_name,
                        self.daily_limit_fallback_model,
                    )
                    active_kwargs = self._fallback_kwargs(kwargs)
                    attempt = 0
                    continue
                raise
            except groq.BadRequestError as exc:
                if "tool_use_failed" in str(exc) and attempt < self.tool_call_retries - 1:
                    logger.warning(
                        "Groq tool_use_failed (async); retrying step (%d/%d).",
                        attempt + 1,
                        self.tool_call_retries,
                    )
                    attempt += 1
                    continue
                raise


def _create_usage_tracker() -> dict[str, int]:
    return {
        "gemini": 0,
        "groq": 0,
        "fallbacks": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def _record_message_usage(
    tracker: dict[str, int],
    provider: str,
    model_name: str,
    ai_msg: BaseMessage,
) -> None:
    tracker[provider] += 1
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
    tracker["input_tokens"] += in_tok
    tracker["output_tokens"] += out_tok
    tracker["total_tokens"] += tot_tok
    role_label = "PRIMARY Google Gemini" if provider == "gemini" else "BACKUP Groq"
    logger.info(
        "Agent LLM handled by %s (%s) | tokens: in=%d out=%d total=%d",
        role_label,
        model_name,
        in_tok,
        out_tok,
        tot_tok,
    )


class HybridAgentChatModel(BaseChatModel):
    """Gemini-first, Groq-backup LangChain chat model supporting bind_tools and ToolStrategy."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    primary_model: ChatGoogleGenerativeAI
    backup_model: ReliableChatGroq
    gemini_max_attempts: int = 2
    usage_stats: dict[str, int] = Field(default_factory=_create_usage_tracker)
    bound_tools: Optional[list[Any]] = None
    bound_tool_choice: Any = None
    bound_tool_kwargs: dict[str, Any] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "hybrid-gemini-groq-chat"

    @property
    def model_name(self) -> str:
        return f"{self.primary_model.model} (backup: {self.backup_model.model_name})"

    def reset_usage_stats(self) -> None:
        for key in list(self.usage_stats.keys()):
            self.usage_stats[key] = 0

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> "HybridAgentChatModel":
        bound = HybridAgentChatModel(
            primary_model=self.primary_model,
            backup_model=self.backup_model,
            gemini_max_attempts=self.gemini_max_attempts,
            bound_tools=list(tools),
            bound_tool_choice=tool_choice,
            bound_tool_kwargs=dict(kwargs),
        )
        # Share the parent's mutable tracker reference so model.usage_stats aggregates bound calls
        object.__setattr__(bound, "usage_stats", self.usage_stats)
        return bound

    def _runnable_for(self, llm: BaseChatModel) -> Any:
        if self.bound_tools is not None:
            kw = dict(self.bound_tool_kwargs)
            if self.bound_tool_choice is not None:
                kw["tool_choice"] = self.bound_tool_choice
            return llm.bind_tools(self.bound_tools, **kw)
        return llm

    def _invoke_primary(self, messages: list[BaseMessage], stop: list[str] | None) -> BaseMessage:
        runnable = self._runnable_for(self.primary_model)
        call_kw = {"stop": stop} if stop else {}
        # Suppress duplicate inner callback traces; outer HybridAgentChatModel span traces this turn
        inner_cfg = {"callbacks": []}
        for attempt in range(self.gemini_max_attempts):
            try:
                msg = runnable.invoke(messages, config=inner_cfg, **call_kw)
                _record_message_usage(
                    self.usage_stats, "gemini", self.primary_model.model, msg
                )
                return msg
            except Exception as exc:
                if not _is_retryable_provider_error(exc):
                    raise
                if _is_daily_limit(exc) or attempt == self.gemini_max_attempts - 1:
                    raise
                logger.warning(
                    "Agent primary Gemini (%s) retryable error (%s); retrying once in 3.0s.",
                    self.primary_model.model,
                    type(exc).__name__,
                )
                time.sleep(3.0)
        raise RuntimeError("Unreachable Gemini retry state")

    async def _ainvoke_primary(
        self, messages: list[BaseMessage], stop: list[str] | None
    ) -> BaseMessage:
        runnable = self._runnable_for(self.primary_model)
        call_kw = {"stop": stop} if stop else {}
        inner_cfg = {"callbacks": []}
        for attempt in range(self.gemini_max_attempts):
            try:
                msg = await runnable.ainvoke(messages, config=inner_cfg, **call_kw)
                _record_message_usage(
                    self.usage_stats, "gemini", self.primary_model.model, msg
                )
                return msg
            except Exception as exc:
                if not _is_retryable_provider_error(exc):
                    raise
                if _is_daily_limit(exc) or attempt == self.gemini_max_attempts - 1:
                    raise
                logger.warning(
                    "Agent primary Gemini (%s) async retryable error (%s); retrying once in 3.0s.",
                    self.primary_model.model,
                    type(exc).__name__,
                )
                await asyncio.sleep(3.0)
        raise RuntimeError("Unreachable Gemini async retry state")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        try:
            ai_msg = self._invoke_primary(messages, stop)
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])
        except Exception as primary_exc:
            if not _is_retryable_provider_error(primary_exc):
                raise
            self.usage_stats["fallbacks"] += 1
            logger.warning(
                "Agent primary Gemini (%s) unavailable (%s, status=%s); falling back to Groq (%s).",
                self.primary_model.model,
                type(primary_exc).__name__,
                _extract_status_code(primary_exc),
                self.backup_model.model_name,
            )
            runnable = self._runnable_for(self.backup_model)
            call_kw = {"stop": stop} if stop else {}
            try:
                ai_msg = runnable.invoke(messages, config={"callbacks": []}, **call_kw)
                active_groq = (
                    self.backup_model.daily_limit_fallback_model
                    if self.backup_model._daily_limit_active
                    and self.backup_model.daily_limit_fallback_model
                    else self.backup_model.model_name
                )
                _record_message_usage(self.usage_stats, "groq", active_groq, ai_msg)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except Exception as backup_exc:
                # If Gemini only hit a per-minute RPM limit (not daily RPD), wait once for RPM reset
                if _is_retryable_provider_error(backup_exc) and not _is_daily_limit(primary_exc):
                    logger.warning(
                        "Backup Groq unavailable while Gemini hit transient/RPM limit; "
                        "waiting 20.0s for Gemini RPM window reset."
                    )
                    time.sleep(20.0)
                    try:
                        ai_msg = self._invoke_primary(messages, stop)
                        return ChatResult(generations=[ChatGeneration(message=ai_msg)])
                    except Exception as retry_exc:
                        if _is_retryable_provider_error(retry_exc):
                            raise ProvidersExhaustedError(
                                f"Both Gemini ({self.primary_model.model}) and Groq "
                                f"({self.backup_model.model_name}) are rate-limited or unavailable."
                            ) from retry_exc
                        raise
                if _is_retryable_provider_error(backup_exc):
                    raise ProvidersExhaustedError(
                        f"Both Gemini ({self.primary_model.model}) and Groq "
                        f"({self.backup_model.model_name}) are rate-limited or unavailable."
                    ) from backup_exc
                raise

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        try:
            ai_msg = await self._ainvoke_primary(messages, stop)
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])
        except Exception as primary_exc:
            if not _is_retryable_provider_error(primary_exc):
                raise
            self.usage_stats["fallbacks"] += 1
            logger.warning(
                "Agent primary Gemini (%s) async unavailable (%s, status=%s); falling back to Groq (%s).",
                self.primary_model.model,
                type(primary_exc).__name__,
                _extract_status_code(primary_exc),
                self.backup_model.model_name,
            )
            runnable = self._runnable_for(self.backup_model)
            call_kw = {"stop": stop} if stop else {}
            try:
                ai_msg = await runnable.ainvoke(messages, config={"callbacks": []}, **call_kw)
                active_groq = (
                    self.backup_model.daily_limit_fallback_model
                    if self.backup_model._daily_limit_active
                    and self.backup_model.daily_limit_fallback_model
                    else self.backup_model.model_name
                )
                _record_message_usage(self.usage_stats, "groq", active_groq, ai_msg)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except Exception as backup_exc:
                if _is_retryable_provider_error(backup_exc) and not _is_daily_limit(primary_exc):
                    logger.warning(
                        "Backup Groq unavailable (async) while Gemini hit transient/RPM limit; "
                        "waiting 20.0s for Gemini RPM window reset."
                    )
                    await asyncio.sleep(20.0)
                    try:
                        ai_msg = await self._ainvoke_primary(messages, stop)
                        return ChatResult(generations=[ChatGeneration(message=ai_msg)])
                    except Exception as retry_exc:
                        if _is_retryable_provider_error(retry_exc):
                            raise ProvidersExhaustedError(
                                f"Both Gemini ({self.primary_model.model}) and Groq "
                                f"({self.backup_model.model_name}) are rate-limited or unavailable."
                            ) from retry_exc
                        raise
                if _is_retryable_provider_error(backup_exc):
                    raise ProvidersExhaustedError(
                        f"Both Gemini ({self.primary_model.model}) and Groq "
                        f"({self.backup_model.model_name}) are rate-limited or unavailable."
                    ) from backup_exc
                raise


def _build_agent_models() -> tuple[ChatGoogleGenerativeAI, ReliableChatGroq]:
    google_key = os.getenv("GOOGLE_API_KEY")
    if not google_key:
        raise ValueError("GOOGLE_API_KEY is not set in the environment or .env file.")
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise ValueError("GROQ_API_KEY is not set in the environment or .env file.")

    primary = ChatGoogleGenerativeAI(
        model=PRIMARY_AGENT_GEMINI_MODEL,
        api_key=google_key,
        max_retries=1,
        timeout=30.0,
    )
    backup = ReliableChatGroq(
        model=BACKUP_AGENT_GROQ_MODEL,
        api_key=groq_key,
        temperature=0,
        reasoning_effort="none",
        max_retries=3,
        timeout=30.0,
        daily_limit_fallback_model=SECONDARY_AGENT_GROQ_MODEL,
    )
    return primary, backup


_primary_agent_llm, _backup_agent_llm = _build_agent_models()

model = HybridAgentChatModel(
    primary_model=_primary_agent_llm,
    backup_model=_backup_agent_llm,
)

# Retained for backwards compatibility if imported directly
eval_chat_model = _backup_agent_llm