from mosaic.render import draw_sprite
from mosaic.library.sprite import Sprite 
from mosaic.library.library import SpriteLibrary
from mosaic.color import downscale

from pathlib import Path

import cv2 as cv
import numpy as np
from mosaic.paths import DATA

import math
from mosaic.models import Placement
from mosaic.search.search import Search

SCALE = 2

def child_paths(folder: str | Path) -> Iterator[Path]:
    """Yield every file and subfolder under folder, at any depth."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    yield from folder.rglob("*")

paths = []
count = 0
for path in child_paths(DATA / "sprites"):
    paths.append(path)
    count += 1

spritelib = SpriteLibrary(paths)
image = cv.imread(str(DATA / "targets" / "target10.webp"))
if image is None:
    raise FileNotFoundError("couldn't read target.jpg")
target = downscale(image, 512).astype(np.float32)   # from mosaic.color

canvas = np.full_like(target, 255)
SCALE = max(image.shape[:2]) / max(target.shape[:2])
display = np.full_like(image, 255, dtype=np.float32)
search = Search(target, spritelib)

for _ in range(5000):
    row = search.run_search(canvas, 2000, 5, 20, 5)
    if row is None:
        continue
    p = Placement(int(row[0]), *map(float, row[1:]))

    sprite_data = spritelib.get_sprite_data(p.sprite_id)
    draw_sprite(canvas, sprite_data, p)

    sprite = spritelib.sprites[p.sprite_id]
    full = cv.imread(str(DATA / sprite.path), cv.IMREAD_UNCHANGED).astype(np.float32)
    full[..., :3] *= full[..., 3:] / 255
    shrink = max(sprite.width, sprite.height) / max(full.shape[:2])
    big = Placement(p.sprite_id, p.x * SCALE, p.y * SCALE, p.scale * SCALE * shrink, p.rotation)
    draw_sprite(display, full, big)

    view = np.rint(display.clip(0, 255)).astype(np.uint8)
    cv.imwrite(DATA / "output" / "output.png", view)
    cv.imshow("canvas", view)
    cv.waitKey(1)

cv.waitKey(0)
cv.destroyAllWindows()