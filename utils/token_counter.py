"""Token counter utility for estimating token usage in text."""

import re
from typing import List

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
    _encoding = tiktoken.get_encoding("cl100k_base")
except ImportError:
    TIKTOKEN_AVAILABLE = False
    _encoding = None


class TokenCounter:
    """Token counter for estimating token counts in text.

    Uses tiktoken (cl100k_base encoding) when available for accurate counting.
    Falls back to a Chinese-aware heuristic otherwise.
    """

    def count(self, text: str) -> int:
        """
        Count tokens in text. Uses tiktoken if available, otherwise heuristic.

        Args:
            text: Input text to count tokens for.

        Returns:
            Number of tokens.
        """
        if not text:
            return 0

        if TIKTOKEN_AVAILABLE:
            try:
                return len(_encoding.encode(text))
            except Exception:
                pass

        return self._heuristic_count(text)

    def _heuristic_count(self, text: str) -> int:
        """Fallback heuristic: Chinese ~1.5 chars/token, English ~4 chars/token."""
        chinese_chars = len(re.findall(r'[一-鿿]', text))
        non_chinese_text = re.sub(r'[一-鿿]', ' ', text)
        non_chinese_words = len(non_chinese_text.split())
        return int(chinese_chars / 1.5) + non_chinese_words

    def count_batch(self, texts: List[str]) -> int:
        """Count total tokens across multiple texts."""
        return sum(self.count(text) for text in texts)

    def count_chunks(self, chunks) -> int:
        """Count total tokens in a list of DocumentChunk objects."""
        return sum(self.count(chunk.text) for chunk in chunks)


def count_tokens(text: str) -> int:
    """
    Count tokens in text using tiktoken or fall back to estimation.

    Uses tiktoken with cl100k_base encoding (GPT-4/GPT-3.5-turbo) if available.
    Falls back to character-based estimation if tiktoken is not installed.

    Args:
        text: Input text to count tokens for.

    Returns:
        Number of tokens in the text.
    """
    if not text:
        return 0

    if TIKTOKEN_AVAILABLE:
        try:
            return len(_encoding.encode(text))
        except Exception:
            pass

    return len(text) // 2