from mosaic.paths import CACHE
import numpy as np

import hashlib

CACHE_VERSION = 1   # bump when you change the processing code

def fingerprint(paths, max_side=128):
    """Hash of each file's path, size and modification time, plus settings.

    >>> import tempfile
    >>> from pathlib import Path
    >>> folder = tempfile.TemporaryDirectory()
    >>> f = Path(folder.name) / "a.png"
    >>> _ = f.write_bytes(b"abc")
    >>> before = fingerprint([f])
    >>> before == fingerprint([f])
    True
    >>> before == fingerprint([f], max_side=64)
    False
    >>> _ = f.write_bytes(b"abcd")
    >>> before == fingerprint([f])
    False
    >>> folder.cleanup()
    """
    h = hashlib.sha256(f"{CACHE_VERSION},{max_side}".encode())

    for path in paths:
        info = path.stat()
        h.update(f"|{path},{info.st_size},{info.st_mtime_ns}".encode())

    return h.hexdigest()

def save_cache(lib, paths):
    s = lib.sprites
    np.savez(CACHE,
             fingerprint=fingerprint(paths),
             atlas=lib.atlas,
             widths=[x.width for x in s],
             heights=[x.height for x in s],
             offsets=[x.offset for x in s],
             colors=[x.average_color for x in s],
             paths=[x.path for x in s])

def is_cache_valid(paths):
    if not CACHE.exists():
        return False
    
    with np.load(CACHE) as data:
        return str(data["fingerprint"]) == fingerprint(paths)