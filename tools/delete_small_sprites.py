"""Delete PNG sprites whose width or height is below a minimum

    python delete_small_sprites.py data/sprites --min-size 16
    python delete_small_sprites.py data/sprites --min-size 16 --delete
"""
import argparse
import struct
from pathlib import Path


def png_size(path):
    with open(path, "rb") as file:
        head = file.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", head[16:24])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--min-size", type=int, default=16)
    parser.add_argument("--delete", action="store_true", help="really delete the files")
    args = parser.parse_args()

    if not args.folder.is_dir():
        parser.error(f"not a folder: {args.folder}")

    total = matched = 0
    for path in sorted(args.folder.rglob("*.png")):
        total += 1
        size = png_size(path)
        if size is None:
            print(f"unreadable, kept: {path}")
        elif min(size) < args.min_size:
            matched += 1
            print(f"{size[0]}x{size[1]}  {path}")
            if args.delete:
                path.unlink()

    action = "deleted" if args.delete else "would delete"
    print(f"\n{action} {matched} of {total} sprites (min size {args.min_size})")


if __name__ == "__main__":
    main()