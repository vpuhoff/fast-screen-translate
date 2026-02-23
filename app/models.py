from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


Point = Tuple[int, int]


@dataclass(slots=True)
class OcrPhrase:
    id: int
    text: str
    bbox: List[Point]
    confidence: float


@dataclass(slots=True)
class TranslationItem:
    id: int
    translated_text: str

