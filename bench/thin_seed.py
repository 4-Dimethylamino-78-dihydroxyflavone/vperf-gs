"""Copy a staged scene with only some of its seed points, to test how many a run needs.

    python thin_seed.py <staged scene> <new scene> --keep 0.25

The new scene shares the first one's images (hard links, so no space is used)
and its cameras, and keeps an even `--keep` share of the points in
sparse/0/points3D.bin: every point, a half, a quarter. Training each copy
with sweep.py shows where thinning a dense cloud starts to cost quality.
"""

import argparse
import os
import shutil
import struct
from pathlib import Path


def records(data: bytes):
    """Each point's bytes in a COLMAP points3D.bin, whatever its track length."""
    (count,) = struct.unpack_from("<Q", data, 0)
    at = 8
    for _ in range(count):
        (track,) = struct.unpack_from("<Q", data, at + 43)
        end = at + 51 + 8 * track
        yield data[at:end]
        at = end


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep", type=float, required=True, help="share of the points to keep, 0 to 1")
    cli = ap.parse_args()

    model = cli.out / "sparse" / "0"
    model.mkdir(parents=True)
    for name in ("cameras.bin", "images.bin"):
        shutil.copyfile(cli.scene / "sparse" / "0" / name, model / name)
    for source in (cli.scene / "images").rglob("*"):
        if source.is_file():
            target = cli.out / "images" / source.relative_to(cli.scene / "images")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)

    points = list(records((cli.scene / "sparse" / "0" / "points3D.bin").read_bytes()))
    keep = max(1, round(len(points) * cli.keep))
    # Point i stays when the running quota steps over it, which spreads the kept ones evenly.
    kept = [p for i, p in enumerate(points) if (i + 1) * keep // len(points) > i * keep // len(points)]
    (model / "points3D.bin").write_bytes(struct.pack("<Q", len(kept)) + b"".join(kept))
    print(f"[thin] {len(kept):,} of {len(points):,} points -> {cli.out}")


if __name__ == "__main__":
    main()
