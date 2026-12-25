from mosaic.library.sprite import Sprite
import math

import cv2 as cv
import numpy as np

from mosaic.paths import DATA
from mosaic.color import average_color, downscale

def draw_sprite(canvas: np.ndarray, sprite: np.ndarray, placement: Placement):

    h, w = sprite.shape[:2]
    cos = placement.scale * math.cos(placement.rotation)
    sin = placement.scale * math.sin(placement.rotation)

    ox, oy = 0.5 - w / 2, 0.5 - h / 2
    matrix = np.array([
        [cos, -sin, placement.x - 0.5 + cos * ox - sin * oy],
        [sin,  cos, placement.y - 0.5 + sin * ox + cos * oy],
    ])

    size = (canvas.shape[1], canvas.shape[0])
    layer = cv.warpAffine(sprite.astype(np.float32), matrix, size,
                          flags=cv.INTER_LINEAR)
    canvas[:] = layer[..., :3] + canvas * (1 - layer[..., 3:] / 255)