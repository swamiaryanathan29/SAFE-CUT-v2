"""
Token counter module for SAFE-CUT.
Supports exact tiktoken counting if available, with robust BPE/whitespace fallback.
"""

from typing import Optional

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False


class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name
        self.encoder = None
        if _TIKTOKEN_AVAILABLE:
            try:
                self.encoder = tiktoken.get_encoding(encoding_name)
            except Exception:
                self.encoder = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.encoder is not None:
            return len(self.encoder.encode(text))
        # Fallback estimation: average 1 token ~= 4 chars or 0.75 words
        # A conservative standard estimate for English text:
        words = text.strip().split()
        char_count = len(text)
        return max(1, int(max(len(words) * 1.3, char_count / 3.8)))

    def truncate_to_budget(self, text: str, budget: int) -> str:
        """Truncate text to strictly fit within budget tokens."""
        if budget <= 0 or not text:
            return ""
        if self.encoder is not None:
            tokens = self.encoder.encode(text)
            if len(tokens) <= budget:
                return text
            return self.encoder.decode(tokens[:budget])

        # Fallback truncation by words approximating budget
        words = text.strip().split()
        approx_word_limit = int(budget / 1.3)
        truncated = " ".join(words[:approx_word_limit])
        return truncated
