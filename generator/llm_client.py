"""LLM client implementation with OpenAI-compatible API and retry mechanism."""

import asyncio
import logging
from typing import Optional, Union

from openai import OpenAI, APIError, APIConnectionError, RateLimitError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)
from langchain_core.prompts import ChatPromptTemplate

from config import LLMConfig

logger = logging.getLogger(__name__)


class LLMClient:
    """LLM client with OpenAI-compatible API and retry mechanism.

    Provides both synchronous and asynchronous completion methods.
    """

    def __init__(self, config: LLMConfig) -> None:
        """Initialize LLM client with configuration."""
        self.config = config

        client_kwargs = {
            "api_key": config.api_key,
            "timeout": config.timeout,
        }

        if config.api_base:
            client_kwargs["base_url"] = config.api_base

        self.client = OpenAI(**client_kwargs)
        self.max_retries = config.max_retries

        logger.info(
            f"LLMClient initialized with model={config.model_name}, "
            f"api_base={config.api_base or 'default'}, "
            f"max_retries={config.max_retries}"
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((APIConnectionError, RateLimitError, APIError)),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_llm(
        self,
        messages: list,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Internal method to call LLM with retry mechanism."""
        response = self.client.chat.completions.create(
            model=self.config.model_name,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
        )

        return response.choices[0].message.content or ""

    async def async_complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Async version of complete() — runs LLM call in a thread to avoid blocking."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.complete, prompt, system_prompt, max_tokens
        )

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate completion for a single prompt."""
        messages = [
            {
                "role": "system",
                "content": system_prompt or "You are a helpful assistant.",
            },
            {"role": "user", "content": prompt},
        ]

        return self._call_llm(messages, max_tokens)

    async def async_complete_from_template(
        self,
        template: ChatPromptTemplate,
        **kwargs: Union[str, int, float],
    ) -> str:
        """Async version of complete_from_template()."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.complete_from_template(template, **kwargs)
        )

    def complete_from_template(
        self,
        template: ChatPromptTemplate,
        **kwargs: Union[str, int, float],
    ) -> str:
        """Generate completion from a ChatPromptTemplate."""
        formatted_messages = template.format_messages(**kwargs)

        messages = [
            {
                "role": msg.type if msg.type in ("system", "user", "assistant") else "user",
                "content": str(msg.content),
            }
            for msg in formatted_messages
        ]

        return self._call_llm(messages)

    def __repr__(self) -> str:
        return (
            f"LLMClient(model={self.config.model_name}, "
            f"api_base={self.config.api_base or 'default'}, "
            f"max_retries={self.max_retries})"
        )


__all__ = ["LLMClient"]