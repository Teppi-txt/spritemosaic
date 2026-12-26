import cv2 as cv
from mosaic.paths import DATA
import numpy as np

def generate_diff_map(target: np.ndarray, canvas: np.ndarray):
    diff = ((canvas - target) ** 2).sum(axis=2, dtype=np.float64)

    view = np.sqrt(diff / 3) # scale it down
    heat = cv.applyColorMap(np.rint(view).astype(np.uint8), cv.COLORMAP_INFERNO)
    cv.imwrite(str(DATA / "diff.png"), heat)

    return diff