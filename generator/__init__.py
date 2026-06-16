"""Generator module for context assembly and answer generation."""

from .context_assembler import ContextAssembler
from .prompt_templates import (
    SYSTEM_TEMPLATE,
    DEFAULT_USER_TEMPLATE,
    MULTIHOP_TEMPLATE,
    SUMMARY_TEMPLATE,
    get_default_prompt,
    get_multihop_prompt,
    get_summary_prompt,
)
from .llm_client import LLMClient

__all__ = [
    "ContextAssembler",
    "LLMClient",
    "SYSTEM_TEMPLATE",
    "DEFAULT_USER_TEMPLATE",
    "MULTIHOP_TEMPLATE",
    "SUMMARY_TEMPLATE",
    "get_default_prompt",
    "get_multihop_prompt",
    "get_summary_prompt",
]
