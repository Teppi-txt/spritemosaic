import numpy as np
from evaluate import score_simple, score_scaled, score_affine
import math

def check(name, got, expected):
    status = "ok  " if abs(got - expected) < 1e-6 else "FAIL"
    print(status, name, got, expected)

def solid_sprite(h, w):
    s = np.full((h, w, 4), 10, np.float32)
    s[..., 3] = 255
    return s

canvas = np.zeros((4, 4, 3), np.float32)
target = np.full((4, 4, 3), 10, np.float32)
solid = solid_sprite(2, 2)

# score_simple: left, top
for left, top, exp in [(1, 1, -1200), (-1, -1, -300), (10, 10, 0)]:
    check(f"simple {left},{top}",
          score_simple(canvas, target, solid, left, top), exp)

# score_scaled, and score_affine with no rotation: cx, cy, scale
for cx, cy, s, exp in [(2, 2, 1.0, -1200), (0, 0, 1.0, -300),
                       (11, 11, 1.0, 0), (2, 2, 2.0, -4800),
                       (0, 0, 2.0, -1200), (1.5, 1.5, 0.5, -300),
                       (2.75, 2, 1.0, -1200), (2.5, 2, 1.0, -1200)]:
    check(f"scaled {cx},{cy},{s}",
          score_scaled(canvas, target, solid, cx, cy, s), exp)
    check(f"affine {cx},{cy},{s}",
          score_affine(canvas, target, solid, cx, cy, s, 0), exp)

# rotation
for s, r, exp in [(1, 0, -1200), (1, math.pi/2, -1200),
                  (2, math.pi/2, -4800), (2, math.pi/4, -3600)]:
    check(f"rotate {s},{r:.2f}",
          score_affine(canvas, target, solid, 2, 2, s, r), exp)

# direction: top-left should turn to top-right
corner = np.zeros((2, 2, 4), np.float32)
corner[0, 0] = (10, 10, 10, 255)
t = np.zeros((4, 4, 3), np.float32)
t[0:2, 2:4] = 10
check("direction",
      score_affine(canvas, t, corner, 2, 2, 2.0, math.pi/2), -1200)

# wide sprite: catches w/h mix-ups and box size errors
c = np.zeros((10, 10, 3), np.float32)
t10 = np.full((10, 10, 3), 10, np.float32)
wide = solid_sprite(2, 6)
for s, expected in [(0.8, (-2400, -2400, -3000)),
                    (1.0, (-3600, -3600, -4200)),
                    (1.6, (-12000, -12000, -9600))]:
    for r, exp in zip((0, math.pi/2, math.pi/4), expected):
        check(f"wide {s},{r:.2f}",
              score_affine(c, t10, wide, 5, 5, s, r), exp)

assert not canvas.any() and not c.any(), "scoring must not modify the canvas"