"""How much of a trained splat hangs in the air: its share away from a reference cloud.

    python floaters.py <splat.ply> <reference cloud.ply>

Held-out PSNR hardly sees floaters, since the held-out views sit on the same
path as the ones trained on. This measures them without a view: for every
splat, the distance to the nearest point of a cloud that marks where the
surfaces are (a dense reconstruction of the same dataset), in units of the
cloud's own spacing. It prints the share of the splats, and of their summed
opacity, past 5, 20 and 100 spacings.

A dense cloud does not reach everywhere the photos do, so some of what this
counts is honest background. Compare two splats of one scene against one
cloud; do not read a single figure as a floater count.

Run with the trainer's Python (NumPy, SciPy, plyfile).
"""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def xyz(vertex) -> np.ndarray:
    return np.stack([np.asarray(vertex[a], dtype=np.float64) for a in "xyz"], axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splat", type=Path)
    ap.add_argument("cloud", type=Path)
    cli = ap.parse_args()

    cloud = xyz(PlyData.read(str(cli.cloud))["vertex"])
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    tree = cKDTree(cloud)
    # The cloud's spacing: the median distance from a point to its nearest neighbour.
    sample = cloud[:: max(1, len(cloud) // 50_000)]
    spacing = float(np.median(tree.query(sample, k=2, workers=-1)[0][:, 1]))

    vertex = PlyData.read(str(cli.splat))["vertex"]
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64)))
    away = tree.query(xyz(vertex), workers=-1)[0] / spacing

    print(f"[floaters] {cli.splat}: {len(away):,} splats; cloud {len(cloud):,} points, spacing {spacing:.4g}")
    for limit in (5, 20, 100):
        far = away > limit
        print(f"[floaters]   past {limit:>3} spacings: {100.0 * far.mean():5.2f} % of the splats, "
              f"{100.0 * opacity[far].sum() / opacity.sum():5.2f} % of the opacity")


if __name__ == "__main__":
    main()
