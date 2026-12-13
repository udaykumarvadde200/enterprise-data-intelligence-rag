"""Minimal Groq OpenAI-compatible chat client for controlled hosted LLM evaluation."""

from __future__ import annotations

import json
import os
import time
from urllib import error as url_error
from urllib import request as url_request

from app.llm.ollama_client import IncompleteGenerationError


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def _load_groq_api_key() -> str:
    """Read GROQ_API_KEY from environment or project .env without logging its value."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing or empty. Set it in your environment or .env file."
        )
    return key


class GroqClient:
    """Drop-in replacement for OllamaClient targeting Groq's Chat Completions API."""

    def __init__(
        self,
        model: str = "llama-3.1-8b-instant",
        temperature: float = 0.0,
        response_format: str | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        timeout: float | None = 60.0,
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.response_format = response_format
        self.num_predict = num_predict
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self._api_key = api_key.strip() if api_key else _load_groq_api_key()
        self.last_response_metadata: dict = {}

    def invoke(self, prompt: str) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if self.response_format == "json":
            payload["response_format"] = {"type": "json_object"}
        if self.num_predict is not None:
            payload["max_tokens"] = self.num_predict

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "enterprise-data-intelligence-rag-eval/1.0",
        }

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = url_request.Request(
                GROQ_CHAT_URL,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with url_request.urlopen(req, timeout=self.timeout or 60.0) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                break
            except url_error.HTTPError as exc:
                last_exc = exc
                if exc.code == 429 and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else (2.0 ** attempt)
                    time.sleep(min(delay, 30.0))
                    continue
                raise RuntimeError(
                    f"Groq API request failed with HTTP {exc.code} for model={self.model!r}."
                ) from None
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(2.0 ** attempt)
                    continue
                raise RuntimeError(
                    f"Groq API request failed ({type(exc).__name__}) for model={self.model!r}."
                ) from None
        else:
            raise RuntimeError(
                f"Groq API request exhausted retries ({type(last_exc).__name__}) for model={self.model!r}."
            )

        choices = raw.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"Groq API returned empty choices for model={self.model!r}.")
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        self.last_response_metadata = {
            "provider": "groq",
            "model": raw.get("model", self.model),
            "finish_reason": finish_reason,
            "usage": usage,
        }
        if self.num_predict is not None and finish_reason == "length":
            raise IncompleteGenerationError(
                f"Groq generation for model={self.model!r} stopped at max_tokens={self.num_predict} "
                "(finish_reason='length')."
            )
        content = (choice.get("message") or {}).get("content")
        return content if isinstance(content, str) else ""
