from mosaic.render import draw_sprite
from sprite import Sprite 
from library import SpriteLibrary

from pathlib import Path

import cv2 as cv
import numpy as np
from mosaic.paths import DATA

import math
from mosaic.models import Placement

MOCK_PLACEMENTS = [
    Placement(0, x=128, y=128),                              # unchanged, top left
    Placement(1, x=384, y=128, scale=2.0),                   # doubled, top right
    Placement(2, x=128, y=384, rotation=72),        # turned 90° clockwise
    Placement(0, x=384, y=384),                 # half transparent
    Placement(1, x=256, y=256, rotation=math.radians(45)),   # middle
    Placement(2, x=276, y=266),                              # overlaps the middle one
    Placement(0, x=0, y=256),                                # half off the left edge
]

def child_paths(folder: str | Path) -> Iterator[Path]:
    """Yield every file and subfolder under folder, at any depth."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    yield from folder.rglob("*")

paths = []
count = 0
for path in child_paths(DATA / "sprites" / "Bosses"):
    if (count % 150 == 0):
        paths.append(path)
    count += 1

spritelib = SpriteLibrary(paths)
canvas = np.full((512, 512, 3), 255, dtype=np.float32)

for p in MOCK_PLACEMENTS:
    sprite_data = spritelib.get_sprite_data(p.sprite_id)
    draw_sprite(canvas, sprite_data, p)

view = np.rint(canvas.clip(0, 255)).astype(np.uint8)
cv.imshow("canvas", view)

cv.waitKey(0)
cv.destroyAllWindows()