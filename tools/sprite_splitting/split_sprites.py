#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

EXTENSIONS = {".png", ".webp", ".gif", ".bmp", ".tga"}


def split_sheet(path, out_dir, prefix, start, args):
    rgba = np.array(Image.open(path).convert("RGBA"))
    alpha = rgba[..., 3]
    if alpha.min() == 255:
        print(f"SKIP {path.name}: no transparency")
        return []

    mask = alpha > args.alpha
    grown = mask
    if args.merge > 0:
        grown = ndimage.binary_dilation(mask, np.ones((3, 3)), iterations=args.merge)
    labels, _ = ndimage.label(grown, structure=np.ones((3, 3)))
    labels[~mask] = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        
        own = labels[box] == i
        
        if own.sum() < args.min_area:
            continue
        
        sprite = rgba[box].copy()

        # try to remove neighbors that are poking into the bounding box (should be rare)
        near = ndimage.binary_dilation(own, np.ones((3, 3)), iterations=2)
        sprite[~(own | (near & ~mask[box]))] = 0
        name = f"{prefix}_{start + len(saved):04d}.png"
        Image.fromarray(sprite).save(out_dir / name)
        y, x = box
        saved.append((name, (x.start, y.start, x.stop - x.start, y.stop - y.start)))
    print(f"{path.name}: {len(saved)} sprites")
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--alpha", type=int, default=64, help="pixels above this alpha are solid")
    p.add_argument("--merge", type=int, default=0, help="join parts about 2*N pixels apart")
    p.add_argument("--min-area", type=int, default=30, help="drop specks smaller than this")
    args = p.parse_args()

    src, dst = args.input.resolve(), args.output.resolve()
    files = sorted(
        f for f in src.rglob("*")
        if f.is_file() and f.suffix.lower() in EXTENSIONS and not f.is_relative_to(dst)
    )

    counts, rows = {}, []
    for f in files:
        rel = f.relative_to(src)

        # only keep the first subfolder
        group = rel.parts[0] if len(rel.parts) > 1 else ""
        prefix = group.lower().replace(" ", "-")[:12] or "root"
        start = counts.get(prefix, 0)

        try:
            saved = split_sheet(f, dst / group, prefix, start, args)
        except OSError as e:
            print(f"SKIP {rel}: {e}")
            continue
        
        counts[prefix] = start + len(saved)
        for name, box in saved:
            rows.append([(Path(group) / name).as_posix(), rel.as_posix(), *box])

    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "manifest.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["sprite", "source", "x", "y", "width", "height"])
        writer.writerows(rows)
    print(f"Done: {len(rows)} sprites from {len(files)} files")


if __name__ == "__main__":
    main()