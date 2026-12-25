from mosaic.library.sprite import Sprite
import cv2 as cv
import numpy as np

from mosaic.paths import DATA
from mosaic.color import average_color, downscale

def draw_sprite(canvas: np.ndarray, sprite: np.ndarray, placement: Placement):
    h, w = sprite.shape[:2]
    center = (round(w / 2), round(h / 2))

    rotation = cv.getRotationMatrix2D(center, placement.rotation, placement.scale)
    rotation[0, 2] += placement.x - (w / 2)
    rotation[1, 2] += placement.y - (h / 2)

    size = (canvas.shape[1], canvas.shape[0])
    layer = cv.warpAffine(sprite.astype(np.float32), rotation, size, flags=cv.INTER_LINEAR)
    alpha = layer[..., 3:] / 255        
    canvas[:] = layer[..., :3] + canvas * (1 - alpha)