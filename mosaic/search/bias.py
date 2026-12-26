import cv2 as cv
from mosaic.paths import DATA
import numpy as np

def generate_diff_map(target: np.ndarray, canvas: np.ndarray):
    diff = ((canvas - target) ** 2).sum(axis=2, dtype=np.float64)
    return diff