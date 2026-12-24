from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Config:
    reproduction_factor: int
    batch_count: int
    prune_count: int
    generations: int
    sprite_count: int
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.min_scale <= self.max_scale:
            raise ValueError("need 0 < min_scale <= max_scale")
        
        for name in ("output_size", "sprite_count", "batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

@dataclass(frozen=True, slots=True)
class Placement:
    sprite_id: int
    x: float
    y: float
    scale: float = 1.0
    rotation: float = 0.0 #degrees clockwise
    def to_row(self) -> tuple[float, ...]:
        return (self.sprite_id, self.x, self.y, self.scale, self.rotation)

    @classmethod
    def from_row(cls, row) -> Placement:
        sprite_id, *rest = row
        return cls(int(sprite_id), *(float(v) for v in rest))