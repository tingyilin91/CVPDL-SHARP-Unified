"""v3 entry point: photo(s) -> free-viewpoint 3D scene (L20 pipeline, final configuration).

One process per batch:
  1. photo registration (EXIF rotation and focal length) -> data/photos_sharp/
  2. VLM scene parse (Qwen3.5-4B) + SAM 2.1 masks + gravity (GeoCalib) + camera arc plan
  3. L20: SHARP once, object separation and rigid fixes, object removal plate (Qwen-Image-Edit, 4-bit),
     back layers and side completion, border expansion (FLUX.1 Fill, 4-bit), border lift with depth clamp,
     de-vignetting and colour harmonisation, assembly
Intermediate data goes to work/; src/export.py copies the results to outputs/.

Usage (from the project root):  python src/run_v3.py input_photos/a.jpg [input_photos/b.jpg ...]
"""
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
os.environ.setdefault("L20_TAG", "v3")
os.environ.setdefault("L20_DIAG", "0")      # production outputs only
os.environ.setdefault("L20_RESID", "0")     # final configuration: no residual-hole pass
sys.path[:0] = [str(SRC / "core"), str(SRC)]

import l20_one  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python src/run_v3.py <photo> [...]")
    l20_one.main()
