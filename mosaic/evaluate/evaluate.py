import math
from numba import njit, prange
import numpy as np

from mosaic.color import sample_bilinear

def score_simple(canvas, target, sprite, left, top):
    delta = 0.0
    h, w = sprite.shape[:2]
    ch, cw = canvas.shape[:2]
    for sy in range(h):
        for sx in range(w):
            y, x = sy + top, sx + left

            if not ((0 <= x < cw) and (0 <= y < ch)):
                continue
            
            alpha = float(sprite[sy, sx, 3]) / 255

            for c in range(3):
                old = float(canvas[y, x, c])
                goal = float(target[y, x, c])
                new = float(sprite[sy, sx, c]) + old * (1 - alpha)
                delta += (new - goal) * (new - goal) - (old - goal) * (old - goal)
    return delta

def score_scaled(canvas, target, sprite, cx, cy, scale):
    # loop through all 
    h, w = sprite.shape[:2]
    ch, cw = canvas.shape[:2]
    delta = 0.0

    x0 = cx - (0.5 * scale * w)
    x1 = cx + (0.5 * scale * w)
    y0 = cy - (0.5 * scale * h)
    y1 = cy + (0.5 * scale * h)

    x0 = math.floor(max(x0, 0))
    y0 = math.floor(max(y0, 0))
    x1 = math.ceil(min(x1, cw))
    y1 = math.ceil(min(y1, ch))

    for x in range(x0, x1):
        for y in range(y0, y1):
            offsetx, offsety = x - cx + 0.5, y - cy + 0.5
            sx = math.floor(offsetx/scale + w/2)
            sy = math.floor(offsety/scale + h/2)

            if (sx < 0 or sx >= w or sy < 0 or sy >= h):
                continue

            alpha = float(sprite[sy, sx, 3]) / 255

            for c in range(3):
                old = float(canvas[y, x, c])
                goal = float(target[y, x, c])
                new = float(sprite[sy, sx, c]) + old * (1 - alpha)
                delta += (new - goal) * (new - goal) - (old - goal) * (old - goal)
    return delta

def score_affine(canvas, target, sprite, cx, cy, scale, rotation):
    # loop through all 
    h, w = sprite.shape[:2]
    ch, cw = canvas.shape[:2]
    delta = 0.0

    cosr = math.cos(rotation)
    sinr = math.sin(rotation)

    half_w = 0.5 * scale * (w * abs(cosr) + h * abs(sinr))
    half_h = 0.5 * scale * (w * abs(sinr) + h * abs(cosr))

    x0 = cx - half_w
    x1 = cx + half_w
    y0 = cy - half_h
    y1 = cy + half_h

    x0 = math.floor(max(x0, 0))
    y0 = math.floor(max(y0, 0))
    x1 = math.ceil(min(x1, cw))
    y1 = math.ceil(min(y1, ch))

    for x in range(x0, x1):
        offsetx = x - cx + 0.5

        for y in range(y0, y1):
            offsety = y - cy + 0.5

            qx = offsetx * cosr + offsety * sinr
            qy = -offsetx * sinr + offsety * cosr

            sx = math.floor(qx/scale + w/2)
            sy = math.floor(qy/scale + h/2)

            if (sx < 0 or sx >= w or sy < 0 or sy >= h):
                continue

            alpha = float(sprite[sy, sx, 3]) / 255

            for c in range(3):
                old = float(canvas[y, x, c])
                goal = float(target[y, x, c])
                new = float(sprite[sy, sx, c]) + old * (1 - alpha)
                delta += (new - goal) * (new - goal) - (old - goal) * (old - goal)
    return delta

@njit
def score_bilinear(canvas, target, sprite, cx, cy, scale, rotation):
    """Performs score_affine with bilinear scaling"""
        # loop through all 
    h, w = sprite.shape[:2]


    ch, cw = canvas.shape[:2]
    delta = 0.0

    cosr = math.cos(rotation)
    sinr = math.sin(rotation)

    half_w = 0.5 * scale * ((w + 1) * abs(cosr) + (h + 1) * abs(sinr))
    half_h = 0.5 * scale * ((w + 1) * abs(sinr) + (h + 1) * abs(cosr))

    x0 = cx - half_w
    x1 = cx + half_w
    y0 = cy - half_h
    y1 = cy + half_h

    x0 = math.floor(max(x0, 0))
    y0 = math.floor(max(y0, 0))
    x1 = math.ceil(min(x1, cw))
    y1 = math.ceil(min(y1, ch))

    for x in range(x0, x1):
        offsetx = x - cx + 0.5

        for y in range(y0, y1):
            offsety = y - cy + 0.5

            qx = offsetx * cosr + offsety * sinr
            qy = -offsetx * sinr + offsety * cosr

            sx = qx/scale + w/2
            sy = qy/scale + h/2

            bil_color = sample_bilinear(sprite, sx, sy)

            alpha = bil_color[3] / 255

            keep = 1 - alpha

            ob = float(canvas[y, x, 0])
            og = float(canvas[y, x, 1])
            orr = float(canvas[y, x, 2])

            tb = float(target[y, x, 0])
            tg = float(target[y, x, 1])
            tr = float(target[y, x, 2])

            new_error = color_error(bil_color[0] + ob * keep - tb,
                                    bil_color[1] + og * keep - tg,
                                    bil_color[2] + orr * keep - tr)
            old_error = color_error(ob - tb, og - tg, orr - tr)

            delta += new_error - old_error
    return delta

@njit(parallel=True)
def score_batch(canvas, target, atlas, offsets, widths, heights, pool):
    scores = np.zeros(len(pool))
    for i in prange(len(pool)):
        sprite_id = int(pool[i, 0])
        x = pool[i, 1]
        y = pool[i, 2]
        scale = pool[i, 3]
        rotation = pool[i, 4]

        s_offset = offsets[sprite_id]
        w, h = widths[sprite_id], heights[sprite_id]
        sprite = atlas[s_offset:s_offset + h * w * 4].reshape(h, w, 4)
        scores[i] = score_bilinear(canvas, target, sprite, x, y, scale, rotation)
    return scores

@njit
def color_error(db, dg, dr, chroma=3.0):
    """Squared color difference (cares more about hue)."""
    y = 0.114 * db + 0.587 * dg + 0.299 * dr
    cb, cr = db - y, dr - y
    return y * y + chroma * (cb * cb + cr * cr)