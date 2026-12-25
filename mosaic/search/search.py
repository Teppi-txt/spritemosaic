import cv2 as cv
import math 

import numpy as np
from dataclasses import dataclass, field
from mosaic.library.library import SpriteLibrary
from mosaic.color import sample_bilinear
from mosaic.evaluate.evaluate import score_bilinear, score_batch


@dataclass()
class Search():
    target: np.ndarray
    library: SpriteLibrary
    I: np.ndarray = field(init=False)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    average_colors: np.ndarray = field(init=False)
    offsets: np.ndarray = field(init=False)
    widths: np.ndarray = field(init=False)
    heights: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.I = cv.integral(self.target)
        sprites = self.library.sprites
        
        self.average_colors = np.array([s.average_color for s in sprites], np.float64)
        self.offsets = np.array([s.offset for s in sprites], np.int64)
        self.widths = np.array([s.width for s in sprites], np.int64)
        self.heights = np.array([s.height for s in sprites], np.int64)

    def run_search(self, canvas: np.ndarray, sprite_count: int):
        w, h = canvas.shape[:2]
        pool = self.generate_pool(4, max(w, h), sprite_count)

        scores = score_batch(canvas, self.target, self.library.atlas, 
                             self.offsets, self.widths, self.heights, pool)

        rows, best_scores = self.pick_best(pool, scores, 1)
        if best_scores[0] >= 0:
            return None
        return rows[0]    


    def generate_pool(self, min_size: int, max_size: int, sprite_count: int):
        # generate sprite_count regions with their average color
        # select a sprite weighted based on the average color
        pool = np.empty((sprite_count, 5))
        for sprite_num in range(sprite_count):
            region_x, region_y, region_size = self.generate_random_region(min_size, max_size)
            color = self.average_region_color(region_x, region_y, region_size, region_size)

            p = self.color_weights(color)
            i = self.rng.choice(len(p), p=p)

            # choose the scale based on the biggest side
            scale = region_size / max(self.widths[i], self.heights[i])

            rotation = self.rng.uniform(0, 360)
            pool[sprite_num] = (i, region_x, region_y, scale, rotation)
        return pool

    def average_region_color(self, x, y, w, h, rotation):
        # calculate the average color of the target in the region

        cw, ch = self.target.shape[:2]

        cosr = math.cos(rotation)
        sinr = math.sin(rotation)

        half_w = 0.5 * ((cw + 1) * abs(cosr) + (ch + 1) * abs(sinr))
        half_h = 0.5 * ((cw + 1) * abs(sinr) + (ch + 1) * abs(cosr))

        x0 = x - half_w
        x1 = x + half_w
        y0 = y - half_h
        y1 = y + half_h

        x0 = math.floor(max(x0, 0))
        y0 = math.floor(max(y0, 0))
        x1 = math.ceil(min(x1, cw))
        y1 = math.ceil(min(y1, ch))

        r = g = b = a = 0.0
        for cx in range(x0, x1):
            offsetx = cx - x + 0.5

            for cy in range(y0, y1):
                offsety = cy - y + 0.5

                region_x = offsetx * cosr + offsety * sinr + w/2
                region_y = -offsetx * sinr + offsety * cosr
    
                region_x = region_x/scale + w/2
                region_y = region_y/scale + h/2

                bil_color = sample_bilinear(self.target, region_x, region_y)

                b += bil_color[0]
                g += bil_color[1]
                r += bil_color[2]
                a += bil_color[3]
        return b, g, r, a

    def average_region_color(self, x, y, w, h):
        target_h, target_w = self.target.shape[:2]

        x0 = math.floor(x - w/2)
        x1 = math.ceil(x + w/2)
        y0 = math.floor(y - h/2)
        y1 = math.ceil(y + h/2)

        x0 = max(0, min(x0, target_w))
        y0 = max(0, min(y0, target_h))
        x1 = max(0, min(x1, target_w))
        y1 = max(0, min(y1, target_h))

        if ((y1 - y0) * (x1 - x0) == 0):
            return np.zeros(3)

        total = self.I[y1, x1] - self.I[y0, x1] - self.I[y1, x0] + self.I[y0, x0]
        return total / ((y1 - y0) * (x1 - x0))

    def generate_random_region(self, min_size, max_size):
        h, w = self.target.shape[:2]
        x = self.rng.uniform(0, w)
        y = self.rng.uniform(0, h)
        size = math.exp(self.rng.uniform(math.log(min_size), math.log(max_size)))
        return x, y, size

    def color_weights(self, color, temperature=40.0, uniform=0.1):
        # calculate color distance
        d = ((self.average_colors - color) ** 2).sum(axis=1)

        # exponential pdf
        p = np.exp(-(d - d.min()) / (2 * temperature ** 2))
        p /= p.sum()
        return (1 - uniform) * p + uniform / len(p)

    def pick_best(self, pool, scores, k):
        """Return the k best rows and their scores."""
        order = np.argsort(scores)[:k]
        return pool[order], scores[order]

if __name__ == "__main__":
    import doctest
    print(doctest.testmod())