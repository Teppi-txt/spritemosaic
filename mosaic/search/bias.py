import cv2 as cv
from mosaic.paths import DATA
import numpy as np
from mosaic.evaluate.evaluate import color_error

def generate_diff_map(target: np.ndarray, canvas: np.ndarray):
    d = (canvas - target).astype(np.float64)
    return color_error(d[..., 0], d[..., 1], d[..., 2])