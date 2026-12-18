"""Swappable LLM client (Gemini default, Anthropic optional) with retries, JSON repair, and token logging."""

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from config import load_config
from pipeline.audit import log as audit_log

load_dotenv(override=True)


@dataclass(frozen=True)
class LLMJsonResponse:
    """Parsed JSON response and token usage metadata from the LLM."""

    data: dict[str, Any]
    input_tokens: int
    output_tokens: int
    model: str


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class _BaseJsonLLMClient:
    """Shared JSON parsing, single repair retry, and audit token logging."""

    model: str = ""

    def _call_messages(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        raise NotImplementedError

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        document_id: int | None = None,
        article_id: int | None = None,
        db_path: str | Path | None = None,
    ) -> LLMJsonResponse:
        """Call the LLM and parse strict JSON, performing one repair retry if malformed."""
        raw_text, total_in, total_out = self._call_messages(system_prompt, user_prompt)
        try:
            parsed = json.loads(_strip_code_fences(raw_text))
            if not isinstance(parsed, dict):
                raise ValueError("Expected a JSON object.")
        except Exception as first_err:
            repair_prompt = (
                "Your previous response was not valid JSON.\n"
                f"Error: {first_err}\n\n"
                "Fix the formatting and return ONLY a single valid JSON object matching the requested schema. "
                "Do not include markdown fences or commentary.\n\n"
                f"Previous output:\n{raw_text}"
            )
            repaired_text, rep_in, rep_out = self._call_messages(system_prompt, repair_prompt)
            total_in += rep_in
            total_out += rep_out
            parsed = json.loads(_strip_code_fences(repaired_text))
            if not isinstance(parsed, dict):
                raise ValueError("Repaired LLM output was not a JSON object.")

        audit_log(
            document_id=document_id,
            article_id=article_id,
            step="llm_usage",
            detail=f"model={self.model} input_tokens={total_in} output_tokens={total_out}",
            status="ok",
            db_path=db_path,
        )
        return LLMJsonResponse(
            data=parsed,
            input_tokens=total_in,
            output_tokens=total_out,
            model=self.model,
        )


class GeminiLLMClient(_BaseJsonLLMClient):
    """Wrapper around Google GenAI SDK (`google-genai`) for strict JSON generation."""

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        from google import genai

        cfg = load_config()
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.")
        self.model = model or cfg.llm.model
        self.max_tokens = max_tokens or cfg.llm.max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        # AQ.* keys are Google Cloud Vertex AI Express keys; AIza* keys use Gemini Developer API
        if api_key.startswith("AQ."):
            self.client = genai.Client(vertexai=True, api_key=api_key)
        else:
            self.client = genai.Client(api_key=api_key)

    def _call_messages(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        from google.genai import types

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        max_output_tokens=self.max_tokens,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                text = resp.text or ""
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                return text, in_tok, out_tok
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                transient = any(k in msg for k in ("429", "rate", "timeout", "503", "500", "unavailable"))
                if transient and attempt < self.max_retries:
                    time.sleep(2.0 ** attempt)
                    continue
                raise RuntimeError(f"Gemini API error: {exc}") from exc

        raise RuntimeError(f"Gemini API failed after {self.max_retries} attempts: {last_exc}")


class AnthropicLLMClient(_BaseJsonLLMClient):
    """Wrapper around Anthropic Messages API for strict JSON generation."""

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        import anthropic

        cfg = load_config()
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
        self.model = model or cfg.llm.model
        self.max_tokens = max_tokens or cfg.llm.max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout)

    def _call_messages(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        import anthropic

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                text = "".join(
                    blk.text for blk in resp.content if getattr(blk, "type", "") == "text"
                )
                in_tok = int(getattr(resp.usage, "input_tokens", 0))
                out_tok = int(getattr(resp.usage, "output_tokens", 0))
                return text, in_tok, out_tok
            except (
                anthropic.APITimeoutError,
                anthropic.APIConnectionError,
                anthropic.RateLimitError,
                anthropic.InternalServerError,
            ) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(2.0 ** attempt)
            except Exception as exc:
                raise RuntimeError(f"Anthropic API error: {exc}") from exc

        raise RuntimeError(f"Anthropic API failed after {self.max_retries} attempts: {last_exc}")


def get_llm_client(
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
) -> _BaseJsonLLMClient:
    """Return the configured LLM client ('gemini' or 'anthropic')."""
    cfg = load_config()
    selected = (provider or cfg.llm.provider).strip().lower()
    if selected == "gemini":
        return GeminiLLMClient(model=model, max_tokens=max_tokens)
    if selected == "anthropic":
        return AnthropicLLMClient(model=model, max_tokens=max_tokens)
    raise ValueError(f"Unsupported LLM provider: {selected}")
