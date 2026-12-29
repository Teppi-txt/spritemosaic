import cv2 as cv
import math 

import numpy as np
from dataclasses import dataclass, field
from mosaic.library.library import SpriteLibrary
from mosaic.color import sample_bilinear
from mosaic.evaluate.evaluate import score_bilinear, score_batch, color_error
from mosaic.search.bias import generate_diff_map


@dataclass()
class Search():
    target: np.ndarray
    library: SpriteLibrary
    I: np.ndarray = field(init=False)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    # cache for color pick weights
    cdfs: dict = field(default_factory=dict)

    # cache for picking region location
    pos_cdf: np.ndarray = field(init=False)

    average_colors: np.ndarray = field(init=False)
    offsets: np.ndarray = field(init=False)
    widths: np.ndarray = field(init=False)
    heights: np.ndarray = field(init=False)

    diff: np.ndarray = field(init=False)

    # number of placements able to be returned by search
    placement_limit: int = field(init=False)

    # debugging values
    heat: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.I = cv.integral(self.target)
        sprites = self.library.sprites
        
        self.average_colors = np.array([s.average_color for s in sprites], np.float64)
        self.offsets = np.array([s.offset for s in sprites], np.int64)
        self.widths = np.array([s.width for s in sprites], np.int64)
        self.heights = np.array([s.height for s in sprites], np.int64)

        self.size_ra = float(max(self.target.shape[:2]))
        self.placement_limit = 5

    def run_search(self, canvas: np.ndarray, sprite_count: int, generations: int,
                   survivors: int, offspring: int):
        self.diff = generate_diff_map(self.target, canvas)
        self.pos_cdf = self.build_position_cdf()

        view = np.rint(np.sqrt(self.diff / 3)).astype(np.uint8)
        self.heat = cv.applyColorMap(view, cv.COLORMAP_INFERNO) 

        w, h = canvas.shape[:2]
        pool = self.generate_pool(10, max(w, h), sprite_count)
        scores = self.score_pool(canvas, pool)
        pool, scores = self.pick_best(pool, scores, survivors)

        cv.imshow("heatmap", self.heat)

        for _ in range(generations):
            children = self.mutate_pool(pool, offspring)
            child_scores = self.score_pool(canvas, children)
            pool, scores = self.pick_best(np.vstack([pool, children]),
                                        np.concatenate([scores, child_scores]), survivors)

        best = np.argmin(scores)

        if scores[best] >= 0:
            return []
        
        return self.pick_non_overlapping(pool, scores)

    def score_pool(self, canvas, pool):
        return score_batch(canvas, self.target, self.library.atlas, self.offsets, self.widths, self.heights, pool)

    def mutate_pool(self, pool: np.ndarray, offspring: int):
        h, w = self.target.shape[:2]

        # copy offspring children
        children = np.repeat(pool, offspring, axis=0)
        n = len(children)

        ids = children[:, 0].astype(int)
        longest = np.maximum(self.widths, self.heights)
        size = children[:, 3] * longest[ids]

        # little shifts in position, scale, rotation (relative)
        x = np.clip(children[:, 1] + self.rng.normal(0, 0.2, n) * size, 0, w)
        y = np.clip(children[:, 2] + self.rng.normal(0, 0.2, n) * size, 0, h)
        size = np.clip(size * np.exp(self.rng.normal(0, 0.15, n)), 4, max(w, h))
        rotation = (children[:, 4] + self.rng.normal(0, 0.25, n)) % (2 * math.pi)

        # chance to swap out a sprite
        for j in np.flatnonzero(self.rng.random(n) < 0.1):
            color = self.average_region_color(x[j], y[j], size[j], size[j])
            ids[j] = self.pick_sprite(color)

        return np.column_stack((ids, x, y, size / longest[ids], rotation))

    def keep_best_per_parent(self, pool, scores, children, child_scores):
        n = len(pool)
        placements = children.reshape(n, -1, 5)
        p_scores = child_scores.reshape(n, -1)

        rows = np.arange(n)
        best = p_scores.argmin(axis=1)
        better = p_scores[rows, best] < scores

        pool = np.where(better[:, None], placements[rows, best], pool)
        scores = np.where(better, p_scores[rows, best], scores)
        return pool, scores


    def generate_pool(self, min_size: int, max_size: int, sprite_count: int):
        # generate sprite_count regions with their average color
        # select a sprite weighted based on the average color
        pool = np.empty((sprite_count, 5))
        for sprite_num in range(sprite_count):
            region_x, region_y, region_size = self.generate_random_region(min_size, max_size)
            color = self.average_region_color(region_x, region_y, region_size, region_size)

            i = self.pick_sprite(color)

            # choose the scale based on the biggest side
            scale = region_size / max(self.widths[i], self.heights[i])

            rotation = self.rng.uniform(0, 2 * math.pi)
            pool[sprite_num] = (i, region_x, region_y, scale, rotation)
        return pool

    def pick_non_overlapping(self, pool, scores, min_ratio=0.6):
        chosen = []
        boxes = []

        order = np.argsort(scores)
        best = scores[order[0]]

        for n in order:
            if scores[n] >= 0 or scores[n] > min_ratio * best:
                break

            sprite_id, x, y, scale, rotation = pool[n]
            w, h = self.widths[int(sprite_id)] + 1, self.heights[int(sprite_id)] + 1
            cos, sin = abs(math.cos(rotation)), abs(math.sin(rotation))

            # calculate the big bounding box
            hw = 0.5 * scale * (w * cos + h * sin)
            hh = 0.5 * scale * (w * sin + h * cos)

            if any(abs(x - bx) < hw + bw and abs(y - by) < hh + bh for bx, by, bw, bh in boxes):
                continue

            chosen.append(pool[n])
            boxes.append((x, y, hw, hh))
            if len(chosen) == self.placement_limit:
                break

        return chosen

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
        r = self.rng.random() * self.pos_cdf[-1]
        pick = int(np.searchsorted(self.pos_cdf, r, side="right"))
        row, col = divmod(pick, self.diff.shape[1])
        size = math.exp(self.rng.uniform(math.log(min_size), math.log(max_size)))

        #cv.circle(self.heat, (col, row), 1, (0, 255, 0), -1)
        return col, row, size

    def build_position_cdf(self, uniform=0.25):
        p = self.diff.ravel() / max(self.diff.sum(), 1e-9)
        return np.cumsum((1 - uniform) * p + uniform / p.size)

    def color_weights(self, color, temperature=40.0, uniform=0.1):
        # calculate color distance
        diff = self.average_colors - color
        d = color_error(diff[:, 0], diff[:, 1], diff[:, 2])

        # exponential pdf
        p = np.exp(-(d - d.min()) / (2 * temperature ** 2))
        p /= p.sum()
        return (1 - uniform) * p + uniform / len(p)

    def pick_best(self, pool, scores, k):
        order = np.argsort(scores)[:k]
        return pool[order], scores[order]

    def pick_sprite(self, color):
        key = tuple(int(v) // 32 for v in color)
        cdf = self.cdfs.get(key)

        if cdf is None:
            center = (np.array(key) + 0.5) * 32
            cdf = np.cumsum(self.color_weights(center))
            self.cdfs[key] = cdf
            
        r = self.rng.random() * cdf[-1]
        return int(np.searchsorted(cdf, r, side="right"))


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())