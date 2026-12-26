from mosaic.library.sprite import Sprite
import cv2 as cv
import numpy as np

import mosaic.pipeline.cache as cache

from mosaic.paths import DATA
from mosaic.color import average_color, downscale

class SpriteLibrary:
    #sprites: list[Sprite]
    #atlas: ndarray[] store the global sprite bytestream in an array and offsets in the sprite objects

    def __init__(self, paths: list[Path]):
        if cache.is_cache_valid(paths):
            print("cache valid")
            self.load_cache()
        else:
            print("cache invalid")
            self.build(paths)
            cache.save_cache(self, paths)

    def load_cache(self) -> None:
        with np.load(cache.CACHE) as data:
            self.atlas = data["atlas"]
            rows = zip(data["widths"].tolist(), data["heights"].tolist(),
                       data["paths"].tolist(), data["colors"].tolist(),
                       data["offsets"].tolist())
            self.sprites = [
                Sprite(i, w, h, path, tuple(color), offset)
                for i, (w, h, path, color, offset) in enumerate(rows)
            ]

    def build(self, paths: list[Path]) -> None:
        self.sprites: list[Sprite] = []
        chunks, offset = [], 0

        for path in paths:
            id = len(self.sprites)
            image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if image is None:
                print(f"skipping {path}")
                continue

            elif image is not None and image.ndim == 2:
                image = cv.cvtColor(image, cv.COLOR_GRAY2BGRA)
            elif image is not None and image.shape[2] == 3:
                image = cv.cvtColor(image, cv.COLOR_BGR2BGRA)

            color = average_color(image) # straight alpha, so first

            f = image.astype(np.float32)
            f[..., :3] *= f[..., 3:] / 255
            image = np.rint(downscale(f)).astype(np.uint8)
            height, width = image.shape[:2]

            sprite = Sprite(id, width, height, path.relative_to(DATA).as_posix(), color, offset)
            self.sprites.append(sprite)
            chunks.append(image.ravel())
            offset += image.size

        if len(chunks) > 0:
            self.atlas = np.concatenate(chunks)

        cache.save_cache(self, paths)
    

    def get_sprite_data(self, sprite_id: int):
        s = self.sprites[sprite_id]
        end = s.offset + s.width * s.height * 4
        
        return self.atlas[s.offset:end].astype(np.float32).reshape(s.height, s.width, 4)