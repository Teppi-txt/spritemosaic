from dataclasses import dataclass
import numpy as np
import mosaic.color as colorutil

@dataclass(frozen=True, slots=True)
class Sprite:
    id: int
    width: int
    height: int
    path: str
    average_color: tuple[int, int, int] # in opencv bgr ordering
    offset: int = 0

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("sprite size must be positive")
