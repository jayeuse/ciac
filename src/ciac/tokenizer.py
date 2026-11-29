"""Built-in tokenizers for budget enforcement."""

from __future__ import annotations

import math


class ConservativeTokenizer:
    """Deterministic heuristic tokenizer that overestimates slightly to prevent overflow."""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return math.ceil(len(text.encode("utf-8")) / 3.5)
