"""Score a trained splat against held-out photos at a size of your choosing.

The trainer's own test PSNR is taken at the size it trained at, so a quarter-size
run is scored against quarter-size photos and looks better than it is. This
renders the saved PLY at any divisor of the photos and scores it there, so runs
trained at different sizes can be compared on the same pixels.

    python eval_ply.py <run dir> <scene> --downsample 1 --out scores.json

<run dir> holds the trainer's config.json and output.ply (vperf-gs: <output>/train,
with --ply <output>/splat.ply); <scene> is the staged scene it trained on
(images/ + sparse/0). Run with the trainer's Python, with
its src folder on PYTHONPATH.

Each view is also scored after a per-channel gain and offset fitted to that
photo (psnr_cc). A splat trained with per-photo exposure correction is drawn at
the photos' average exposure, so the plain score charges it for the exposure
of each held-out photo; the corrected score does not.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.metrics import psnr, ssim
from trainer.config.config import AppearanceConfig, RasterConfig
from trainer.data.colmap import load_colmap, load_colmap_image
from trainer.data.ply import load_ply
from trainer.frontend.factory import create_training_device


def color_corrected(image: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """The render with each channel's gain and offset fitted to the photo by least squares."""
    out = np.empty_like(image)
    for c in range(3):
        r, p = image[..., c].ravel(), photo[..., c].ravel()
        var = r.var()
        gain = float(((r - r.mean()) * (p - p.mean())).mean() / var) if var > 1e-12 else 1.0
        out[..., c] = gain * image[..., c] + (p.mean() - gain * r.mean())
    return np.clip(out, 0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--downsample", type=int, default=1)
    ap.add_argument("--stride", type=int, default=8, help="held-out views are those with index %% stride == 0")
    ap.add_argument("--offset", type=int, default=0,
                    help="score the views with index %% stride == offset instead: any other offset is "
                         "views the splat trained on, which shows how far it fits what it was given")
    ap.add_argument("--sort-pairs", type=int, default=96_000_000,
                    help="tile-pair capacity; a splat trained small covers many more tiles when drawn large")
    ap.add_argument("--ply", type=Path, help="the splat, when it is not <run dir>/output.ply")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--save", type=Path, help="write each scored render here as a PNG, to look at")
    cli = ap.parse_args()
    ply = cli.ply or cli.run / "output.ply"

    config = json.loads((cli.run / "config.json").read_text(encoding="utf-8"))
    args = argparse.Namespace(**config["cli_args"])
    state = load_ply(ply)
    count = len(state["means"])

    dataset = load_colmap(cli.scene, downsample=cli.downsample)
    cameras = dataset.images
    width, height = cameras[0].camera.image_size
    held_out = list(range(cli.offset, len(cameras), cli.stride))

    raster = RasterConfig(mip_enabled=True, kernel_size=state["mip_kernel_size"],
                          z_near_cull=args.z_near_cull, cluster_cull=args.cluster_cull)
    device = create_training_device(args)
    pipe = TrainingPipeline(device, width, height, raster_config=raster,
                            appearance_config=AppearanceConfig(sh_degree=args.sh_degree),
                            max_splats=count, max_sort_pairs=cli.sort_pairs)
    pipe.load_snapshot(**state, reset_optimizer=False)
    pipe.set_extinction_hardness(args.extinction_hardness)

    views = []
    overflow = 0
    render_s = 0.0
    for index in held_out:
        entry = cameras[index]
        started = time.perf_counter()
        pipe.render(entry.camera)
        render_s += time.perf_counter() - started
        stats = pipe.buffers.sort.stats.to_numpy().view(np.uint32)
        overflow += int(stats[1])
        image = np.clip(pipe.read_output_image()[..., :3], 0.0, 1.0)
        photo = load_colmap_image(entry, dataset.image_dir, width, height)[..., :3]
        if cli.save:
            from PIL import Image
            cli.save.mkdir(parents=True, exist_ok=True)
            Image.fromarray((image * 255.0 + 0.5).astype(np.uint8)).save(cli.save / f"{Path(entry.image_name).stem}.png")
        views.append({"index": index, "name": entry.image_name,
                      "psnr": psnr(image, photo), "ssim": ssim(image, photo),
                      "psnr_cc": psnr(color_corrected(image, photo), photo)})

    result = {
        "ply": str(ply), "splats": count,
        "downsample": cli.downsample, "size": [width, height],
        "views": len(views), "sort_overflow": overflow,
        "psnr": float(np.mean([v["psnr"] for v in views])),
        "psnr_cc": float(np.mean([v["psnr_cc"] for v in views])),
        "ssim": float(np.mean([v["ssim"] for v in views])),
        "render_ms": 1000.0 * render_s / max(len(views), 1),
        "per_view": views,
    }
    text = json.dumps(result, indent=1)
    if cli.out:
        cli.out.write_text(text, encoding="utf-8")
    print(f"[eval] {width}x{height}: {result['psnr']:.3f} dB ({result['psnr_cc']:.3f} colour-corrected), "
          f"SSIM {result['ssim']:.4f}, "
          f"{count:,} splats, {overflow} pairs dropped")


if __name__ == "__main__":
    main()
