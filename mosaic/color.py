import numpy as np
import cv2 as cv
import math
from numba import njit

def average_color(pixels: np.ndarray) -> tuple[int, int, int]:
    alpha = pixels[..., 3].astype(np.float64)
    total = alpha.sum()

    if total == 0:
        return (0, 0, 0)
    
    weighted = (pixels[..., :3] * alpha[..., None]).sum(axis=(0, 1)) / total
    return tuple(int(v) for v in weighted.round())

def downscale(image: np.ndarray, max_side: int = 128) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)

    if scale >= 1:
        return image

    size = (max(1, round(width * scale)), max(1, round(height * scale)))

    return cv.resize(image, size, interpolation=cv.INTER_AREA)


@njit
def sample_bilinear(sprite, u, v):
    """Return the 4 channels (BGRA) of the sprite at (u, v)."""
    h, w = sprite.shape[:2]

    u -= 0.5
    v -= 0.5

    x0 = math.floor(u)
    x1 = x0 + 1

    y0 = math.floor(v)
    y1 = y0 + 1

    xpercentage_r = u - x0
    ypercentage_r = v - y0

    xpercentage_l = 1 - xpercentage_r
    ypercentage_l = 1 - ypercentage_r

    b = g = r = a = 0.0

    for row, wy in ((y0, ypercentage_l), (y1, ypercentage_r)):
        if (row < 0 or row >= h):
            continue
    
        for col, wx in ((x0, xpercentage_l), (x1, xpercentage_r)):
            if (col < 0 or col >= w):
                continue

            b += sprite[row, col, 0] * wy * wx
            g += sprite[row, col, 1] * wy * wx
            r += sprite[row, col, 2] * wy * wx
            a += sprite[row, col, 3] * wy * wx

    return b, g, r, a

def read_bgra(path):
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.dtype == np.uint16:
        image = (image // 257).astype(np.uint8)
    if image.ndim == 2:
        return cv.cvtColor(image, cv.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        return cv.cvtColor(image, cv.COLOR_BGR2BGRA)
    return image