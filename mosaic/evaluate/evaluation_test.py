"""Doctests for evaluate.py. Run with: python test_evaluate.py

Setup
-----
>>> import math
>>> import numpy as np
>>> from evaluate import (score_simple, score_scaled, score_affine,
...                       sample_bilinear, score_bilinear, score_batch)

>>> def val(x):
...     return round(float(x), 2) + 0.0

>>> def solid_sprite(h, w):
...     s = np.full((h, w, 4), 10, np.float32)
...     s[..., 3] = 255
...     return s

>>> canvas = np.zeros((4, 4, 3), np.float32)
>>> target = np.full((4, 4, 3), 10, np.float32)
>>> solid = solid_sprite(2, 2)

score_simple (left, top)
------------------------
>>> for left, top in [(1, 1), (-1, -1), (10, 10)]:
...     print(val(score_simple(canvas, target, solid, left, top)))
-1200.0
-300.0
0.0

score_scaled, and score_affine with no rotation (cx, cy, scale)
---------------------------------------------------------------
>>> cases = [(2, 2, 1.0), (0, 0, 1.0), (11, 11, 1.0), (2, 2, 2.0),
...          (0, 0, 2.0), (1.5, 1.5, 0.5), (2.75, 2, 1.0), (2.5, 2, 1.0)]
>>> for cx, cy, s in cases:
...     print(val(score_scaled(canvas, target, solid, cx, cy, s)),
...           val(score_affine(canvas, target, solid, cx, cy, s, 0)))
-1200.0 -1200.0
-300.0 -300.0
0.0 0.0
-4800.0 -4800.0
-1200.0 -1200.0
-300.0 -300.0
-1200.0 -1200.0
-1200.0 -1200.0

Rotation (scale, angle)
-----------------------
>>> for s, r in [(1, 0), (1, math.pi/2), (2, math.pi/2), (2, math.pi/4)]:
...     print(val(score_affine(canvas, target, solid, 2, 2, s, r)))
-1200.0
-1200.0
-4800.0
-3600.0

Direction: the top-left pixel should turn to the top-right.

>>> corner = np.zeros((2, 2, 4), np.float32)
>>> corner[0, 0] = (10, 10, 10, 255)
>>> t = np.zeros((4, 4, 3), np.float32)
>>> t[0:2, 2:4] = 10
>>> val(score_affine(canvas, t, corner, 2, 2, 2.0, math.pi/2))
-1200.0

Wide sprite: catches w/h mix-ups and box size errors
----------------------------------------------------
>>> c = np.zeros((10, 10, 3), np.float32)
>>> t10 = np.full((10, 10, 3), 10, np.float32)
>>> wide = solid_sprite(2, 6)
>>> for s in (0.8, 1.0, 1.6):
...     print([val(score_affine(c, t10, wide, 5, 5, s, r))
...            for r in (0, math.pi/2, math.pi/4)])
[-2400.0, -2400.0, -3000.0]
[-3600.0, -3600.0, -4200.0]
[-12000.0, -12000.0, -9600.0]

sample_bilinear (u, v)
----------------------
>>> p = np.zeros((2, 2, 4), np.float32)
>>> p[0, 0], p[0, 1], p[1, 0], p[1, 1] = 10, 20, 30, 40
>>> for u, v in [(0.5, 0.5), (1.5, 0.5), (1.0, 0.5), (1.25, 0.5), (0.5, 1.0),
...              (1.0, 1.0), (0.0, 0.5), (0.0, 0.0), (2.5, 0.5)]:
...     print(val(sample_bilinear(p, u, v)[0]))
10.0
20.0
15.0
17.5
20.0
25.0
5.0
2.5
0.0

score_bilinear (cx, cy)
-----------------------
Aligned, clipped corner, off canvas, half a pixel right (soft edges).

>>> for cx, cy in [(2, 2), (0, 0), (11, 11), (2.5, 2)]:
...     print(val(score_bilinear(canvas, target, solid, cx, cy, 1.0, 0)))
-1200.0
-300.0
0.0
-1500.0

Large scale and rotated: catches a box that is too small.

>>> big = np.zeros((40, 40, 3), np.float32)
>>> t_big = np.full((40, 40, 3), 10, np.float32)
>>> round(float(score_bilinear(big, t_big, wide, 20, 20, 4.0, 0.3)))
-69876

Scoring must not modify the canvas
----------------------------------
>>> bool(canvas.any() or c.any() or big.any())
False

>>> spr = np.full((2, 2, 4), 10, np.uint8)
>>> spr[..., 3] = 255
>>> cv0 = np.zeros((4, 4, 3), np.float32)
>>> tg = np.full((4, 4, 3), 10, np.float32)
>>> pool = np.array([(0, 11, 11, 1, 0), (0, 2, 2, 1, 0)], float)
>>> score_batch(cv0, tg, spr.ravel(), np.array([0]), np.array([2]),
...             np.array([2]), pool).tolist()
[0.0, -1200.0]
"""

if __name__ == "__main__":
    import doctest
    print(doctest.testmod())

    