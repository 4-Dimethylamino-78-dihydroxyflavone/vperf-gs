"""How much of a trained splat floats in space the cameras saw through.

    python freespace.py <splat.ply> <sparse dir> <reference cloud.ply> [--out carved.ply]

floaters.py counts every splat far from a reference cloud, and so also counts
honest background the cloud never reached. This counts only the splats the
photos show to be wrong: for a sample of the training views it draws the
reference cloud (a dense reconstruction of the same scene) into a small depth
map, and a splat whose centre sits in front of that surface by more than a
margin, where the view could see the surface through it, is in free space.
A splat that does so in at least two views and in a quarter of the views that
see it with a surface behind it is counted as floating.

The cloud and the splats go through the same pinhole projection (lens
distortion is ignored for both), so a dataset with a distorted camera model
still compares fairly. A structure the cloud missed (a thin pole, say) reads
as floating in every trainer's output alike: compare outputs of one scene, and
do not read one figure on its own. Given the reference cloud as the splat,
the script should report nearly nothing; that is its self-check.

--out writes the splat again without the floating ones, header comments kept.
That is for looking at what the measure counts, not for cleaning a result: the
splats left behind were trained with the removed ones in place, and held-out
PSNR fell 1.2 dB on a walked scene (4.2 % removed) and 0.2 dB on an object
(0.7 % removed).

Run with the trainer's Python (NumPy, SciPy, plyfile). Reads binary COLMAP
cameras.bin and images.bin.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import minimum_filter

# Parameter counts of the COLMAP camera models; the first four of each are
# read as fx, fy, cx, cy (or f, cx, cy for the single-focal ones).
MODEL_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
SINGLE_FOCAL = {0, 2, 3, 8, 9}


def read_cameras(path: Path) -> dict[int, tuple[int, int, float, float, float, float]]:
    cameras = {}
    with path.open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cam_id, model, width, height = struct.unpack("<iiQQ", f.read(24))
            params = struct.unpack(f"<{MODEL_PARAMS[model]}d", f.read(8 * MODEL_PARAMS[model]))
            if model in SINGLE_FOCAL:
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[:4]
            cameras[cam_id] = (width, height, fx, fy, cx, cy)
    return cameras


def read_images(path: Path) -> list[tuple[str, np.ndarray, np.ndarray, int]]:
    images = []
    with path.open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(4)
            qw, qx, qy, qz, tx, ty, tz = struct.unpack("<7d", f.read(56))
            cam_id = struct.unpack("<i", f.read(4))[0]
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                name += c
            f.seek(struct.unpack("<Q", f.read(8))[0] * 24, 1)
            rotation = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
            ])
            images.append((name.decode("utf-8"), rotation, np.array([tx, ty, tz]), cam_id))
    images.sort(key=lambda image: image[0])
    return images


def xyz(vertex) -> np.ndarray:
    return np.stack([np.asarray(vertex[a], dtype=np.float32) for a in "xyz"], axis=-1)


def project(points: np.ndarray, rotation, translation, camera, size: int):
    """Pixel index (or -1) and depth of each point in a depth map `size` pixels on its long side."""
    width, height, fx, fy, cx, cy = camera
    s = size / max(width, height)
    w, h = max(1, round(width * s)), max(1, round(height * s))
    cam = points @ rotation.T.astype(np.float32) + translation.astype(np.float32)
    z = cam[:, 2]
    ahead = z > 1e-6
    safe = np.where(ahead, z, 1.0)
    u = np.floor((fx * cam[:, 0] / safe + cx) * s).astype(np.int64)
    v = np.floor((fy * cam[:, 1] / safe + cy) * s).astype(np.int64)
    inside = ahead & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return np.where(inside, v * w + u, -1), z, (h, w)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splat", type=Path)
    ap.add_argument("sparse", type=Path, help="folder with cameras.bin and images.bin")
    ap.add_argument("cloud", type=Path)
    ap.add_argument("--views", type=int, default=48, help="training views sampled, evenly by name")
    ap.add_argument("--size", type=int, default=320, help="depth map long side, pixels")
    ap.add_argument("--margin", type=float, default=0.10,
                    help="how far in front of the surface, as a share of its depth, counts as free space")
    ap.add_argument("--out", type=Path, help="write the splat here without its floating splats")
    cli = ap.parse_args()

    cameras = read_cameras(cli.sparse / "cameras.bin")
    images = read_images(cli.sparse / "images.bin")
    images = images[:: max(1, len(images) // cli.views)][: cli.views]

    cloud = xyz(PlyData.read(str(cli.cloud))["vertex"])
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    splat = PlyData.read(str(cli.splat))
    vertex = splat["vertex"]
    names = {p.name for p in vertex.properties}
    centres = xyz(vertex)
    count = len(centres)
    opacity = (1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64)))
               if "opacity" in names else np.ones(count))
    # Area a splat can cover: its two largest extents, scales being stored as logarithms.
    if {"scale_0", "scale_1", "scale_2"} <= names:
        scales = np.sort(np.stack([np.asarray(vertex[f"scale_{i}"], dtype=np.float64) for i in range(3)], axis=1), axis=1)
        area = opacity * np.exp(scales[:, 1] + scales[:, 2])
    else:
        area = opacity

    seen = np.zeros(count, np.int32)
    front = np.zeros(count, np.int32)
    for _name, rotation, translation, cam_id in images:
        camera = cameras[cam_id]
        pixel, z, (h, w) = project(cloud, rotation, translation, camera, cli.size)
        depth = np.full(h * w, np.inf, np.float32)
        hit = pixel >= 0
        np.minimum.at(depth, pixel[hit], z[hit])
        # Close one-pixel gaps between the cloud's points; foreground wins at edges.
        depth = minimum_filter(depth.reshape(h, w), size=3, mode="nearest").ravel()

        pixel, z, _ = project(centres, rotation, translation, camera, cli.size)
        hit = pixel >= 0
        surface = np.full(count, np.inf, np.float32)
        surface[hit] = depth[pixel[hit]]
        known = np.isfinite(surface)
        seen += known
        front += known & (z < surface * (1.0 - cli.margin))

    floating = (front >= 2) & (front >= 0.25 * seen)
    print(f"[freespace] {cli.splat}: {count:,} splats, {len(images)} views at {cli.size} px, margin {cli.margin:.0%}")
    print(f"[freespace]   floating: {100.0 * floating.mean():5.2f} % of the splats, "
          f"{100.0 * opacity[floating].sum() / opacity.sum():5.2f} % of the opacity, "
          f"{100.0 * area[floating].sum() / area.sum():5.2f} % of the area")
    print(f"[freespace]   seen with a surface behind in no view: {100.0 * (seen == 0).mean():5.2f} % of the splats")

    if cli.out:
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        kept = PlyElement.describe(vertex.data[~floating], "vertex")
        PlyData([kept], text=False, byte_order="<", comments=splat.comments).write(str(cli.out))
        print(f"[freespace]   {cli.out}: {count - int(floating.sum()):,} splats kept")


if __name__ == "__main__":
    main()
