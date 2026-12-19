"""OpenAI-compatible (OpenRouter) LLM client with JSON validation and retries."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from utils.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the LLM call fails after all retries."""


class LLMNotConfiguredError(LLMError):
    """Raised when no API key is available."""


_FENCE_RE = re.compile(r"```(?:json|JSON)?[ \t]*\r?\n?(.*?)```", re.DOTALL)
_MAX_RETRY_AFTER_S = 30.0


def _scan_for_object(text: str) -> str | None:
    """Return the first decodable JSON *object* in text, skipping prose and arrays."""
    decoder = json.JSONDecoder()
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in "{[":
            try:
                obj, end = decoder.raw_decode(text, i)
            except ValueError:
                i += 1
                continue
            if isinstance(obj, dict):
                return text[i:end]
            i = end  # a top-level array is not accepted; skip over it entirely
            continue
        i += 1
    return None


def extract_json_text(text: str) -> str:
    """Return the first JSON object found in `text`.

    Fenced blocks are tried first (only if the block itself starts with an object);
    otherwise every "{" is tried with a real JSON decoder, so prose such as
    "use {answer} like ..." or backticks inside strings do not break parsing.
    Top-level arrays are never accepted.
    """
    decoder = json.JSONDecoder()
    for m in _FENCE_RE.finditer(text):
        block = m.group(1).strip()
        if block.startswith("{"):
            try:
                obj, end = decoder.raw_decode(block)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return block[:end]
    found = _scan_for_object(text)
    if found is None:
        raise ValueError("no JSON object found in model output")
    return found


class _Retryable(Exception):
    def __init__(self, message: str, delay: float | None = None) -> None:
        super().__init__(message)
        self.delay = delay


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
        *,
        backoff_base_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._http = http_client or httpx.Client(timeout=settings.llm_timeout_s)
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep
        self._json_mode_rejected = False

    @property
    def configured(self) -> bool:
        return bool(self.settings.openrouter_api_key)

    # -- transport ---------------------------------------------------------
    def _require_key(self) -> str:
        if not self.settings.openrouter_api_key:
            raise LLMNotConfiguredError(
                "No LLM API key found. Set OPENROUTER_API_KEY in your .env file "
                "(copy .env.example to .env and fill it in)."
            )
        return self.settings.openrouter_api_key

    def _send(self, url: str, key: str, payload: dict[str, Any]) -> httpx.Response:
        try:
            return self._http.post(
                url,
                json=payload,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                timeout=self.settings.llm_timeout_s,
            )
        except httpx.HTTPError as exc:
            raise _Retryable(f"network error: {exc!r}") from exc
        except Exception as exc:  # e.g. httpx.InvalidURL: permanent, not worth retrying
            raise LLMError(f"LLM request could not be sent: {exc!r}") from exc

    @staticmethod
    def _retry_after(resp: httpx.Response) -> float | None:
        raw = resp.headers.get("retry-after")
        if raw is None:
            return None
        try:
            return max(0.0, min(float(raw), _MAX_RETRY_AFTER_S))
        except ValueError:
            return None

    def _post(self, messages: list[dict[str, str]], json_mode: bool) -> str:
        """One logical HTTP call. Raises _Retryable for 429/5xx/network, LLMError otherwise."""
        key = self._require_key()
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
        }
        use_rf = json_mode and self.settings.json_mode and not self._json_mode_rejected
        if use_rf:
            payload["response_format"] = {"type": "json_object"}
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        resp = self._send(url, key, payload)
        if use_rf and resp.status_code == 400:
            # Some (free) models reject response_format: retry once without it and
            # remember, relying on the schema in the prompt instead.
            logger.warning("LLM rejected response_format (%s); retrying without it.", resp.text[:200])
            payload.pop("response_format", None)
            resp = self._send(url, key, payload)
            if resp.status_code != 400:
                self._json_mode_rejected = True
        if resp.status_code == 429 or resp.status_code >= 500:
            raise _Retryable(
                f"HTTP {resp.status_code}: {resp.text[:200]}",
                self._retry_after(resp) if resp.status_code == 429 else None,
            )
        if resp.status_code >= 400:
            raise LLMError(f"HTTP {resp.status_code} from LLM API: {resp.text[:300]}")
        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise _Retryable(f"unexpected response shape: {resp.text[:200]}") from exc
        if not isinstance(content, str) or not content.strip():
            raise _Retryable("empty completion")
        return content

    def _run(
        self,
        messages: list[dict[str, str]],
        json_mode: bool,
        retries: int,
        parse: Callable[[str], Any],
    ) -> Any:
        """Single attempt budget (retries + 1 HTTP calls) shared by transport and parse errors."""
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                content = self._post(messages, json_mode)
            except _Retryable as exc:
                last = exc
                logger.warning("LLM call failed (attempt %d): %s", attempt + 1, exc)
                if attempt < retries:
                    delay = exc.delay if exc.delay is not None else self._backoff_base_s * (2**attempt)
                    self._sleep(delay)
                continue
            try:
                return parse(content)
            except (ValueError, ValidationError) as exc:  # JSONDecodeError is a ValueError
                last = exc
                logger.warning("LLM output invalid (attempt %d): %s", attempt + 1, exc)
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous reply was invalid: {str(exc)[:800]}\n"
                            "Reply again with only a corrected JSON object that matches the schema."
                        ),
                    },
                ]
        raise LLMError(f"LLM request failed after {retries + 1} attempts: {last}")

    # -- public API --------------------------------------------------------
    def complete_json(
        self, system: str, user: str, schema: type[T], *, max_retries: int | None = None
    ) -> T:
        self._require_key()
        retries = self.settings.llm_max_retries if max_retries is None else max_retries
        system_full = (
            f"{system}\n\n"
            "Respond with a single JSON object only (no prose, no markdown) that conforms to "
            "this JSON schema:\n"
            f"{json.dumps(schema.model_json_schema())}"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_full},
            {"role": "user", "content": user},
        ]
        return self._run(
            messages, True, retries, lambda c: schema.model_validate_json(extract_json_text(c))
        )

    def complete_text(self, system: str, user: str) -> str:
        self._require_key()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self._run(messages, False, self.settings.llm_max_retries, lambda c: c)
