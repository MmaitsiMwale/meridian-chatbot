"""
llm_client.py — OpenRouter chat completions with primary/fallback.

Both Haiku and Nemotron go through OpenRouter's OpenAI-compatible API, so the
request shape is identical -- only the model string changes. That lets the
fallback be a literal one-line swap on rate-limit / 5xx errors.

Why primary/fallback?
  Haiku is the most reliable tool-caller in our budget tier. Nemotron is free
  but free-tier on OpenRouter can rate-limit during a live demo. If primary
  fails, we degrade gracefully rather than 500 to the customer.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class LLMClient:
    def __init__(
        self,
        primary_model: str | None = None,
        fallback_model: str | None = None,
    ):
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set")

        self.primary_model = primary_model or os.getenv(
            "PRIMARY_MODEL", "anthropic/claude-haiku-4.5"
        )
        self.fallback_model = fallback_model or os.getenv(
            "FALLBACK_MODEL", "nvidia/nemotron-3-super-120b-a12b:free"
        )

        # OpenRouter recommends these headers for attribution; harmless if absent.
        self.client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "https://github.com/meridian/chatbot-prototype",
                "X-Title": "Meridian Support Bot",
            },
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ):
        """
        Call primary model; on rate-limit / connection / API error, retry on
        fallback. Returns the raw OpenAI ChatCompletion message object so the
        caller can inspect tool_calls vs content.
        """
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            response = self.client.chat.completions.create(
                model=self.primary_model, **kwargs
            )
            return response.choices[0].message
        except (RateLimitError, APIConnectionError, APIError) as e:
            logger.warning(
                "Primary model %s failed (%s). Falling back to %s.",
                self.primary_model,
                type(e).__name__,
                self.fallback_model,
            )
            response = self.client.chat.completions.create(
                model=self.fallback_model, **kwargs
            )
            return response.choices[0].message