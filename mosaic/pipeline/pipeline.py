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


def load_sprite(path: Path) -> np.ndarray:
    image = read_bgra(path).astype(np.float32)
    image[..., :3] *= image[..., 3:] / 255
    return image


def draw_placement(row, library, canvas, display, scale):
    p = Placement(int(row[0]), *map(float, row[1:]))
    draw_sprite(canvas, library.get_sprite_data(p.sprite_id), p)

    sprite = library.sprites[p.sprite_id]
    full = load_sprite(DATA / sprite.path)
    shrink = max(sprite.width, sprite.height) / max(full.shape[:2])
    big = Placement(p.sprite_id, p.x * scale, p.y * scale, p.scale * scale * shrink, p.rotation)
    draw_sprite(display, full, big)

def run(sprite_dir: Path, target_path: Path, output_path: Path, iterations: int = 5000,
        start_path: Path | None = None):
    image = cv.imread(str(target_path))
    if image is None:
        raise FileNotFoundError(f"couldn't read {target_path}")

    paths = sorted(p for p in sprite_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    library = SpriteLibrary(paths)
    target = downscale(image, 512).astype(np.float32)

    blurred = cv.GaussianBlur(target, (0, 0), 3)
    amount = 1.0
    target = np.clip(cv.addWeighted(target, 1 + amount, blurred, -amount, 0), 0, 255)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # cv.imwrite(str(DATA / "output" / "sharpened.png"), target.astype(np.uint8))

    scale = 4
    height, width = target.shape[:2]
    display_size = (width * scale, height * scale)

    if start_path is None:
        canvas = np.full_like(target, 255)
        display = np.full((height * scale, width * scale, 3), 255, np.float32)
    else:
        start = cv.imread(str(start_path))
        if start is None:
            raise FileNotFoundError(f"couldn't read {start_path}")
        display = cv.resize(start, display_size,
                            interpolation=cv.INTER_AREA).astype(np.float32)
        canvas = cv.resize(start, (width, height),
                           interpolation=cv.INTER_AREA).astype(np.float32)

    search = Search(target, library)
    preview_size = (width, height)
    view = np.rint(display.clip(0, 255)).astype(np.uint8)

    video_path = output_path.with_suffix(".mp4")
    video = cv.VideoWriter(str(video_path), cv.VideoWriter_fourcc(*"mp4v"),
                           30, display_size)
    
    if not video.isOpened():
        raise RuntimeError("couldn't open the video writer")

    try:
        video.write(view)
        placed, next_frame = 0, 1

        for _ in range(iterations):
            candidates = search.run_search(canvas, 2000, 5, 20, 5)
            print(f"adding {len(candidates)} placements")

            for row in candidates:
                draw_placement(row, library, canvas, display, scale)

            view = np.rint(display.clip(0, 255)).astype(np.uint8)

            placed += len(candidates)
            if placed >= next_frame:
                video.write(view)
                next_frame = max(placed + 1, int(placed * 1.01))

            cv.imwrite(str(output_path), view)
            cv.imshow("canvas", cv.resize(view, preview_size, interpolation=cv.INTER_AREA))
            cv.waitKey(1)

        for _ in range(90):      # hold the finished image for 3 seconds
            video.write(view)
    finally:
        video.release()

    cv.waitKey(0)
    cv.destroyAllWindows()
    return view