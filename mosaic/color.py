import numpy as np
import cv2 as cv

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

    # premultiplying fix for alpha bleeding
    f = image.astype(np.float32)
    f[..., :3] *= f[..., 3:] / 255

    return cv.resize(f, size, interpolation=cv.INTER_AREA)