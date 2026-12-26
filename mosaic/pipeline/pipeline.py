"""Build a sprite mosaic of a target image."""
from pathlib import Path

import cv2 as cv
import numpy as np

from mosaic.color import downscale, read_bgra
from mosaic.library.library import SpriteLibrary
from mosaic.models import Placement
from mosaic.paths import DATA
from mosaic.render import draw_sprite
from mosaic.search.search import Search

SEARCH_SIZE = 512
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def load_full_sprite(path: Path) -> np.ndarray:
    """Load a sprite at full resolution as premultiplied float32 BGRA."""
    image = read_bgra(path).astype(np.float32)
    image[..., :3] *= image[..., 3:] / 255
    return image


def draw_placement(row, library, canvas, display, scale):
    """Draw one search result on the search canvas and the full-size display."""
    p = Placement(int(row[0]), *map(float, row[1:]))
    draw_sprite(canvas, library.get_sprite_data(p.sprite_id), p)

    sprite = library.sprites[p.sprite_id]
    full = load_full_sprite(DATA / sprite.path)
    shrink = max(sprite.width, sprite.height) / max(full.shape[:2])
    big = Placement(p.sprite_id, p.x * scale, p.y * scale,
                    p.scale * scale * shrink, p.rotation)
    draw_sprite(display, full, big)


def run(sprite_dir: Path, target_path: Path, output_path: Path, iterations: int = 5000):
    """Run the search, saving and previewing the mosaic as it grows."""
    image = cv.imread(str(target_path))
    if image is None:
        raise FileNotFoundError(f"couldn't read {target_path}")

    paths = sorted(p for p in sprite_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    library = SpriteLibrary(paths)
    target = downscale(image, SEARCH_SIZE).astype(np.float32)
    canvas = np.full_like(target, 255)
    display = np.full_like(image, 255, dtype=np.float32)
    scale = max(image.shape[:2]) / max(target.shape[:2])
    search = Search(target, library)

    preview_size = (target.shape[1], target.shape[0])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for _ in range(iterations):
        candidates = search.run_search(canvas, 2000, 5, 20, 5)
        print(f"adding {len(candidates)} placements")

        for row in candidates:
            draw_placement(row, library, canvas, display, scale)

        view = np.rint(display.clip(0, 255)).astype(np.uint8)
        cv.imwrite(str(output_path), view)
        cv.imshow("canvas", cv.resize(view, preview_size, interpolation=cv.INTER_AREA))
        cv.waitKey(1)

    cv.waitKey(0)
    cv.destroyAllWindows()