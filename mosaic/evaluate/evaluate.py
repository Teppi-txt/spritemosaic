import math
from numba import njit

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
def sample_bilinear(sprite, u, v):
    """Return the 4 channels (BGRA) of the sprite at (u, v)."""
    h, w = sprite.shape[:2]

    u -= 0.5
    v -= 0.5

    x0 = math.floor(u)
    x1 = x0 + 1

    y0 = math.floor(v)
    y1 = y0 + 1

    xpercentage_r = u - x0
    ypercentage_r = v - y0

    xpercentage_l = 1 - xpercentage_r
    ypercentage_l = 1 - ypercentage_r

    b = g = r = a = 0.0

    for row, wy in ((y0, ypercentage_l), (y1, ypercentage_r)):
        if (row < 0 or row >= h):
            continue
    
        for col, wx in ((x0, xpercentage_l), (x1, xpercentage_r)):
            if (col < 0 or col >= w):
                continue

            b += sprite[row, col, 0] * wy * wx
            g += sprite[row, col, 1] * wy * wx
            r += sprite[row, col, 2] * wy * wx
            a += sprite[row, col, 3] * wy * wx

    return b, g, r, a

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

            for c in range(3):
                old = float(canvas[y, x, c])
                goal = float(target[y, x, c])

                new = bil_color[c] + old * (1 - alpha)
                delta += (new - goal) * (new - goal) - (old - goal) * (old - goal)
    return delta