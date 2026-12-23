from dataclasses import dataclass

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