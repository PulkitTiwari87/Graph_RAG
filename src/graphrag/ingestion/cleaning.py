"""Whitespace and control-character normalisation.

Deliberately language-agnostic: no stemming, no stop words, no markdown parsing. Chunk offsets refer
to the text this produces, so anything done here has to be done before chunking, not after.
"""

from __future__ import annotations

import re

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BLANK_RUN = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")


def clean_text(text: str) -> str:
    """Normalise line endings, drop control characters, collapse blank runs, strip the ends."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)  # keeps \n and \t, which are outside the ranges above
    text = _TRAILING_SPACE.sub("\n", text)
    text = _BLANK_RUN.sub("\n\n", text)
    return text.strip()
