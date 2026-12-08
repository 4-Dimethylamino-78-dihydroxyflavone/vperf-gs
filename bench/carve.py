"""Remove the splats a dataset's depth maps show to be floating in free space.

    python carve.py <splat.ply> <dataset> <out.ply> [--cloud points.ply]

An experiment, kept for its result: do not clean a splat with it. On a
244-view object set the maps fitted the cloud to 1.1 %, yet the rule flagged
15.7 % of the splats, most of them beyond the cloud where nothing anchors the
fit, and held-out PSNR fell from 29.6 to 26.4 dB. It flags as large a share of
the splat the maps' own trainer made. A single-image depth map fitted by one
scale and shift is a soft hint for a loss, not a surface to cut against.

<dataset> is a Spirula Studio dataset: sparse/0, and depths/<image>.png written
by its geometry step. Those maps come from a single-image depth network, so
each is right only up to a scale and a shift of its own. Here each map is
fitted to the scene: the points of a cloud in the model's frame (--cloud, by
default the dataset's dense cloud) are drawn into the image, and the scale and
shift that take the map's values to their depths are found by least squares,
twice, the second time without the worst tenth. A view whose map then misses
the points by more than --fit is left out.

A splat whose centre lies more than --margin of the depth in front of that
surface, in at least two views and a quarter of the views that see it, is
dropped: the same rule as freespace.py, which counts them. The rest are
written as they were, header comments included.

Projection follows the camera model as far as OPENCV's radial and tangential
terms, since the maps are of the photos as taken, not undistorted ones.

Run with the trainer's Python (NumPy, OpenCV, plyfile).
"""

import argparse
import struct
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from freespace import MODEL_PARAMS, SINGLE_FOCAL, read_images, xyz


def read_lenses(path: Path) -> dict[int, tuple]:
    """width, height, fx, fy, cx, cy, k1, k2, p1, p2 of each camera; the last four 0 where the model has none."""
    lenses = {}
    with path.open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cam_id, model, width, height = struct.unpack("<iiQQ", f.read(24))
            p = struct.unpack(f"<{MODEL_PARAMS[model]}d", f.read(8 * MODEL_PARAMS[model]))
            if model in SINGLE_FOCAL:
                fx = fy = p[0]
                cx, cy, rest = p[1], p[2], p[3:]
            else:
                fx, fy, cx, cy, rest = p[0], p[1], p[2], p[3], p[4:]
            # SIMPLE_RADIAL k; RADIAL k1 k2; OPENCV and FULL_OPENCV k1 k2 p1 p2.
            k1, k2, p1, p2 = {2: (*rest[:1], 0, 0, 0), 3: (*rest[:2], 0, 0)}.get(model, (*rest[:4],) if model in (4, 6) else (0, 0, 0, 0))
            lenses[cam_id] = (width, height, fx, fy, cx, cy, k1, k2, p1, p2)
    return lenses


def project(points, rotation, translation, lens, shape):
    """Pixel index in a map of `shape` (or -1) and depth of each point."""
    width, height, fx, fy, cx, cy, k1, k2, p1, p2 = lens
    h, w = shape
    cam = points @ rotation.T + translation
    z = cam[:, 2]
    ahead = z > 1e-6
    safe = np.where(ahead, z, 1.0)
    x, y = cam[:, 0] / safe, cam[:, 1] / safe
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    # Far outside the frame the distortion polynomial folds back in, and a centre that is
    # not a number projects nowhere: keep to the frame's own field.
    ahead &= np.isfinite(r2) & (r2 < 4.0)
    u = np.floor(np.where(ahead, (fx * xd + cx) * w / width, -1.0)).astype(np.int64)
    v = np.floor(np.where(ahead, (fy * yd + cy) * h / height, -1.0)).astype(np.int64)
    inside = ahead & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return np.where(inside, v * w + u, -1), z


def fitted(values: np.ndarray, pixel: np.ndarray, z: np.ndarray):
    """The map as depths in the model's frame, and how far it then misses the points (median, relative)."""
    near = np.full(values.size, np.inf)
    hit = pixel >= 0
    np.minimum.at(near, pixel[hit], z[hit])
    use = np.isfinite(near) & (values > 0)
    if use.sum() < 200:
        return None, np.inf
    a = np.stack([values[use], np.ones(use.sum())], axis=1)
    target = near[use]
    coef = np.linalg.lstsq(a, target, rcond=None)[0]
    residual = np.abs(a @ coef - target)
    good = residual <= np.quantile(residual, 0.9)
    coef = np.linalg.lstsq(a[good], target[good], rcond=None)[0]
    miss = float(np.median(np.abs(a @ coef - target) / target))
    depth = values * coef[0] + coef[1]
    depth[(values <= 0) | (depth <= 0)] = np.inf
    return depth, miss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splat", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cloud", type=Path, help="points in the model's frame to fit the maps to")
    ap.add_argument("--views", type=int, default=0, help="views used, evenly by name (0: all)")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--fit", type=float, default=0.05, help="a map that misses the points by more than this share is left out")
    cli = ap.parse_args()

    sparse = cli.dataset / "sparse" / "0"
    lenses, images = read_lenses(sparse / "cameras.bin"), read_images(sparse / "images.bin")
    if cli.views:
        images = images[:: max(1, len(images) // cli.views)][: cli.views]
    cloud_path = cli.cloud or next((p for p in sorted((cli.dataset / "dense").glob("*.ply"), reverse=True)), None)
    if cloud_path is None:
        raise SystemExit("no cloud to fit the depth maps to: pass --cloud")
    cloud = xyz(PlyData.read(str(cloud_path))["vertex"]).astype(np.float64)
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    cloud = cloud[:: max(1, len(cloud) // 500_000)]

    ply = PlyData.read(str(cli.splat))
    vertex = ply["vertex"]
    centres = xyz(vertex).astype(np.float64)
    count = len(centres)
    seen, front = np.zeros(count, np.int32), np.zeros(count, np.int32)
    used, misses = 0, []
    for name, rotation, translation, cam_id in images:
        path = cli.dataset / "depths" / (Path(name).stem + ".png")
        values = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
        if values is None or values.ndim != 2:
            continue
        lens = lenses[cam_id]
        pixel, z = project(cloud, rotation, translation, lens, values.shape)
        depth, miss = fitted(values.astype(np.float64).ravel(), pixel, z)
        if depth is None or miss > cli.fit:
            continue
        used += 1
        misses.append(miss)
        pixel, z = project(centres, rotation, translation, lens, values.shape)
        hit = pixel >= 0
        surface = np.full(count, np.inf)
        surface[hit] = depth[pixel[hit]]
        known = np.isfinite(surface)
        seen += known
        front += known & (z < surface * (1.0 - cli.margin))

    floating = (front >= 2) & (front >= 0.25 * seen)
    print(f"[carve] {used} of {len(images)} depth maps fitted, missing the cloud by {100 * float(np.median(misses)) if misses else 0:.1f} % (median)")
    names = {prop.name for prop in vertex.properties}
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64))) if "opacity" in names else np.ones(count)
    print(f"[carve] {int(floating.sum()):,} of {count:,} splats in free space ({100 * floating.mean():.2f} %, "
          f"{100 * opacity[floating].sum() / opacity.sum():.2f} % of the opacity); {100 * (seen == 0).mean():.2f} % seen against no map")
    kept = PlyElement.describe(vertex.data[~floating], "vertex")
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    PlyData([kept], text=False, byte_order="<", comments=ply.comments).write(str(cli.out))
    print(f"[carve] {cli.out}: {count - int(floating.sum()):,} splats")


if __name__ == "__main__":
    main()
