"""Per-segment verdict of the crown filter."""

from __future__ import annotations

from enum import Enum


class SegmentClass(str, Enum):
    """
    Exactly one class per segment. Precedence when several apply:
    BORDER > SMALL > LARGE_CANDIDATE > NORMAL.

    The DataFrame column stores the plain string value ("small", ...), and since
    this enum subclasses `str`, `table.segment_class == SegmentClass.SMALL` works.
    """

    NORMAL = "normal"
    SMALL = "small"
    LARGE_CANDIDATE = "large_candidate"
    BORDER = "border"

    def __str__(self) -> str:  # keeps "small" (not "SegmentClass.SMALL") in prints/LaTeX
        return self.value
