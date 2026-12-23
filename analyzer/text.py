"""Splitting review text into words and clauses.

Training and serving import the same functions, so the model always sees text cut the same way.
"""

import re
from typing import NamedTuple

# Letters of any alphabet, with an optional apostrophe part, so "didn't" stays one word (it carries
# the negation). Numbers are left out: in these reviews they are mostly heights, weights and sizes.
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")

# A new clause starts after sentence punctuation or at a word that usually turns the opinion
# around: "love the colour, but the fabric is thin" holds two separate opinions.
_CLAUSE_BREAK = re.compile(
    r"[.!?;\n]+|\s-+\s|,?\s+(?=(?:but|however|although|though|yet|except|unfortunately|whereas)\b)",
    re.IGNORECASE,
)


class Span(NamedTuple):
    start: int
    end: int
    text: str


def straighten_quotes(text: str) -> str:
    """Replace curly apostrophes one-for-one, so character positions do not move."""
    return text.replace("\u2019", "'").replace("\u2018", "'")


def word_spans(text: str) -> list[Span]:
    """Lower-cased words with their positions in the original text."""
    return [
        Span(m.start(), m.end(), m.group().lower())
        for m in _WORD.finditer(straighten_quotes(text))
    ]


def tokenize(text: str) -> list[str]:
    return [span.text for span in word_spans(text)]


def clauses(text: str) -> list[Span]:
    """Clauses with their positions. Pieces without any letters are dropped."""
    result = []
    start = 0
    for match in [*_CLAUSE_BREAK.finditer(text), None]:
        end = match.start() if match else len(text)
        piece = text[start:end]
        stripped = piece.strip(" ,\t\r\n")
        if _WORD.search(stripped):
            offset = start + piece.index(stripped)
            result.append(Span(offset, offset + len(stripped), stripped))
        if match:
            start = match.end()
    return result
