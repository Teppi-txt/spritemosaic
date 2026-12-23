from sprite import Sprite
import cv2 as cv
import numpy as np

from mosaic.paths import DATA
from mosaic.color import average_color, downscale

class SpriteLibrary:
    #sprites: list[Sprite]
    #atlas: ndarray[] store the global sprite bytestream in an array and offsets in the sprite objects

    def __init__(self, paths: list[Path]):
        self.sprites: list[Sprite] = []
        chunks, offset = [], 0

        for path in paths:
            id = len(self.sprites)
            image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                print(f"skipping {path}")
                continue

            color = average_color(image)          # straight alpha, so first

            f = image.astype(np.float32)
            f[..., :3] *= f[..., 3:] / 255
            image = np.rint(downscale(f)).astype(np.uint8)
            height, width = image.shape[:2]

            sprite = Sprite(id, width, height, path.relative_to(DATA).as_posix(),
                            color, offset)

            sprite = Sprite(id, width, height, path.relative_to(DATA).as_posix(), color, offset)
            self.sprites.append(sprite)
            chunks.append(image.ravel())
            offset += image.size

            print("successfully added sprite " + str(id))
            print(sprite)

        if len(chunks) > 0:
            self.atlas = np.concatenate(chunks)

    def get_sprite_data(self, sprite_id: int):
        s = self.sprites[sprite_id]
        end = s.offset + s.width * s.height * 4
        
        return self.atlas[s.offset:end].reshape(s.height, s.width, 4)