"""How the pipeline's pixel parameters are transferred to another image resolution."""

from __future__ import annotations

from enum import Enum


class ScaleMode(str, Enum):
    RESCALED = "reescalada"  # converted by the resolution ratio (main results)
    LITERAL = "literal"  # config values as they are (reference only)

    def __str__(self) -> str:
        return self.value
