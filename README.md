# vperf-gs

A COLMAP dataset in, a trained Gaussian splat out. `vperf-gs` is the [perf-gs](https://github.com/electronicarts/perf-gs) trainer wrapped as one command that behaves like its sibling tools (vdvlt, vfold, vsky, vppisp, vground), and that takes what dvlt and Spirula Studio write without anything in between.

```
vperf-gs C:\Photos\scene_out_dvlt          ->  C:\Photos\scene_out_dvlt_out_perfgs\splat.ply
vperf-gs C:\Captures\garage                ->  a Spirula Studio dataset: undistorted, seeded from its dense cloud
vperf-gs C:\Photos\scene_out_dvlt -p quality -r 1
vperf-gs C:\Photos\scene_out_dvlt --check  ->  inspect the dataset, run nothing
vperf-gs C:\Photos\scene_out_dvlt --plan   ->  show what would run, run nothing
```

Or drop a dataset folder on the executable. It prints the plan and waits for Enter. Nothing has to be chosen: image size, splat budget, seed points and step count are set from the benchmarks below and from the memory that is free ([What it decides](#what-it-decides)), and every one of them has a flag.

Each brick's answer is a path on stdout, so one feeds the next (PowerShell):

```
$recon = vdvlt C:\Photos\scene -f colmap -y
$splat = vperf-gs $recon -y
```

## What it takes

Any folder with a COLMAP model in it. The model is looked for in `sparse/0`, `colmap/sparse/0`, `sparse`, `colmap/sparse`, `colmap` and the folder itself, text or binary; the images in `images/` beside it, or wherever `--images` says.

| Written by | Layout | Model | Cameras |
|---|---|---|---|
| dvlt (`-f colmap`) | `<out>/colmap/sparse/0` + `<out>/colmap/images` | text, no 2D points | one PINHOLE per image |
| Spirula Studio (`spirula sfm auto`, or the dataset screen) | `<ws>/sparse/0` + `<ws>/images`, and `<ws>/dense/roma.ply` once densified | binary | one OPENCV by default; fisheye and spherical possible |
| COLMAP, and its `image_undistorter` | `sparse/0` or `sparse` + `images` | either | any of COLMAP's 18 |

## What it corrects

perf-gs reads PINHOLE and SIMPLE_PINHOLE models from `<scene>/images` and `<scene>/sparse/0`. Pointed straight at the datasets above, the pinned version (commit `87f287f`) goes wrong in four ways, each seen on real output:

| Dataset | What perf-gs does on its own | What vperf-gs does |
|---|---|---|
| dvlt export | Trains on **every other camera**, silently. dvlt has no 2D points, so each image's second line in `images.txt` is blank, which COLMAP allows. The text reader drops blank lines and then takes every other line. Seen: 3 of 6 views loaded. | Reads the file by COLMAP's rule and stages a binary model. Seen: 56 of 56. |
| Spirula dataset, default camera | Fails. The binary reader skips an OPENCV camera by the wrong parameter count (5 for 8), and the model it then holds has no camera for the images. | Measures the distortion. Below half a pixel the camera is read as a pinhole; above it the images are undistorted first ([Undistorting](#undistorting)). Seen: 762 px of distortion, 463 of 463 views trained. |
| Images over about 2 megapixels | Trains on renders with **splats missing**, silently. The buffer that sorts splats into screen tiles is sized from the splat budget alone; a larger image overflows it and the splats that did not fit are dropped, with one line deep in the log. Seen: 2,936 of 3,000 steps at 12 MP, and 18.5 dB where a quarter of the size scored 25.2. | Sizes the buffer from the image (`--max-sort-pairs`), and says so after a run that overflowed anyway. |
| Any of them | Holds every 8th view out of training, picks quarter size when no size is given, and runs 3,000 steps however many views there are: right for a benchmark, wrong for a model you mean to keep. | Every view trains (`--holdout N` to ask otherwise); size and steps are chosen from the dataset (below). |

It also checks before anything is started, and says what is wrong in one line each: an empty reconstruction, images missing from the folder, images turned or resized since the model was built, poses that are not numbers, a camera no image names, image names that leave the image folder, a splat budget below the seed points, a spherical camera.

## What it does

1. Finds the model and the images, reads both, reports what it found.
2. Decides the image size, the splat budget, the seed points and the step count, and where the output goes.
3. Finds the trainer, and COLMAP when a lens needs it, and names anything missing before running.
4. Compares the memory the system can still hand out with what the run is likely to take.
5. Stages the scene in `<output>/stage`: the registered images, hard-linked (copied across volumes) or undistorted at the training size, and a binary `sparse/0` whose cameras are all PINHOLE. The dataset itself is never written to.
6. Runs the trainer as its own process, printing the command and writing it to `run.txt` with the plan, its exit code and time.
7. Moves the splat to `<output>/splat.ply` and the trainer's own files to `<output>/train`, and removes the stage.

## What it decides

Each rule is a named constant in `src/plan.rs` with the measurement behind it, and each has a flag that overrides it. The measurements are in [Benchmarks](#benchmarks).

| What | Rule | Why | Flag |
|---|---|---|---|
| Image size | The smallest of 1, 1/2, 1/4, 1/8 that brings the long side to 2048 px or under | Held-out quality was level from 1016 px to 2711 px; memory and time were not | `-r` |
| Seed points | The dataset's dense cloud when it has one, thinned evenly to half the preset's budget at most | Quality was level from 81,000 seed points to 2,600,000; a larger seed costs time and memory and is mostly pruned | `--points`, `--seed-points` |
| Splat budget | With a dense seed, the seed's own count, so the trainer can add splats only where it has pruned. Otherwise the preset's | Splats the trainer adds are where the stray ones come from: 3 to 4 % of the splats far from any surface with no room to grow, 9 to 12 % with any | `--max-splats` |
| Steps | 30 for each view trained on, when that is more than the preset's 3,000 (at most 30,000) | 405 views at 3,000 steps scored 22.5 dB; at 12,000, 24.4 dB | `--iters` |
| Sort buffer | 16 splat-tile pairs a pixel, when that is more than the trainer's own | The peak measured was 12 a pixel | `-- --max-sort-pairs N` |

Then it is made to fit. If the run would take more than 85 % of the memory that is free, it gives things up in the order the benchmarks found them cheap: image size down to a 960 px long side, then the splat budget down to 1,000,000, then image size again. What it gave up is one line in the plan:

```
[vperf-gs] fit      1/8 size in place of 1/4 to fit: 9.1 GiB are free to commit and the first choice needs about 11.7
```

### Undistorting

A lens with more than half a pixel of distortion is remapped to a pinhole before training. For the lens models OpenCV shares with COLMAP (SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV) this is done by a short script (`src/undistort.py`, written beside the run) in the trainer's own Python, which already has OpenCV: each JPEG is decoded at the half, quarter or eighth the training needs and remapped on every core. 463 views of 24 MP take about 30 s at an eighth of their size; COLMAP's undistorter, which decodes and resamples every image at full size, took 77 s for 55 views of 12 MP. The pinhole is the widest view through the same optical centre that needs no pixel from outside the photo, and the model's 2D points are moved with it. Fisheye and the other models go to COLMAP's `image_undistorter` (`--undistort colmap` forces it).

## Output

```
<output>/splat.ply    the trained splat (3DGS PLY with one more property, see below)
<output>/run.txt      the plan and every command that ran, its environment, exit code and time
<output>/undistort.py, undistort.json    the remap that ran, when the lens needed one
<output>/train/       the trainer's config.json, log.jsonl, densify_log.jsonl, errors.log
                      and test_psnr.json when --holdout was given
```

The trainer applies Mip-Splatting's 3D filter, on by default, and stores it per splat as a `filter_3D` property with a `trainer mip_kernel_size_v1` comment in the header. A viewer that does not read that property draws the splats without the filter: a little sharper and more prone to shimmer than they were trained.

An output folder that already holds a splat is never overwritten. One left by a run that did not finish is cleared and reused, if `run.txt` shows vperf-gs made it.

`--json <path>` writes the dataset report and the result for a caller that reads a verdict instead of a log:

```jsonc
{
  "tool": "vperf-gs", "version": "0.1.0",
  "dataset": "...", "kind": "dvlt",           // dvlt | spirula | colmap
  "model_dir": "...", "format": "text", "image_dir": "...",
  "views": 56, "images_found": 56, "cameras": 56,
  "camera_models": {"PINHOLE": 56}, "points": 311170,
  "dense_points": null,                       // points in dense/roma.ply, when there is one
  "seed_cloud": null, "seed_points": 311170,  // the cloud the splats start from, when not the model's own
  "size": [4032, 3024],
  "lens": "pinhole",                          // pinhole | negligible | distorted | fisheye | spherical
  "lens_shift_px": null,
  "downsample": 2, "train_size": [2016, 1512], "max_splats": 2600000,
  "notes": [], "warnings": [], "errors": [],
  "result": {"splat": "...", "splats": 361322, "seconds": 52.4, "holdout": null},
  "ok": true                                  // false when errors is not empty
}
```

`--check --json -` prints it on stdout and exits 1 when `errors` is not empty.

## Memory

On Windows, video memory is charged against the same commit limit as ordinary memory. A machine with an idle GPU and a full page file fails inside the trainer with `Vulkan returned a failure`, or with OpenCV unable to allocate one image, and neither names the cause. So the plan shows both numbers:

```
[vperf-gs] memory   25.0 GiB free to commit (18.3 now, and the page file can grow by 6.7), the trainer needs about 16.3
```

A page file with a maximum size set grows when commit runs out, so what is free now undercounts what a run can be given; the room left to grow is read from the registry and counted. A page file the system sizes itself tells nothing, and only what is free now is counted.

The need is an estimate fitted to one machine (`src/mem.rs` has the nine measurements behind it; it was within 12 % of each). What it is made of, for a balanced run: 0.8 GiB for each million splats of budget, 16 bytes for every pixel of every view (the trainer keeps each image on the host twice), 36 bytes for each sort pair past the trainer's own, and about 2.4 GiB that does not change. Views dominate on a large set: 463 views at 1512x1008 are 10.9 GiB of the 16.3. It warns and does not refuse. The quality presets are scaled from the balanced one and measured once.

## Benchmarks

One machine (RTX 4060 Ti 16 GB, Windows), two datasets, balanced preset unless said. Every eighth view was held out, and the splat was scored on those views at one size whatever size it trained at (`bench/eval_ply.py`): the trainer's own figure is taken at the training size, which flatters a small run. Two seeds differ by 0.1 to 0.25 dB, so differences inside that are not differences.

**Image size.** 55 photos of 12 MP with Spirula's poses, 3,000 steps, scored at full size:

| Trained at | Held-out PSNR | Training | Peak memory |
|---|---|---|---|
| 1016x736 | 25.19, 25.44 (two seeds) | 43 to 68 s | 5.1 GiB |
| 1355x982 | 25.20 | 61 s | 6.9 GiB |
| 2033x1473 | 25.51, 25.48 | 111 s | 7.8 to 8.8 GiB |
| 2711x1965 | 25.23 | 179 s | 13.2 GiB |
| 4067x2947, trainer's own sort buffer | 18.51 | 198 s | 19.0 GiB |

At 2033x1473 the quality preset scored 25.39 (273 s, 11.0 GiB), ultrafast 25.51 (67 s), and a budget of 1,000,000 splats 25.51.

**Images that do not match their poses.** The same photos from an older dvlt export scored 16.8 to 17.1 at every size, and only 20.6 to 23.9 on the views they trained on. The poses were not the cause: the photos carry an EXIF rotation of 180 degrees, that engine build ignored it, and the export's images were stored 180 degrees from the poses it wrote. With the images turned to match, one run at 1008x756 scored 22.1 (28.4 on the views it trained on). That is a single run on a repaired export, so it is not a fair comparison of the two sources of poses. A dataset like this trains without an error and comes out blurred, and vperf-gs does not detect it.

**Seed points and budget.** 463 photos of 24 MP trained at 756x504 for 3,000 steps, seeded from thinned copies of a 3.9 million point dense cloud (`bench/thin_seed.py`). Stray is the share of the splats more than 100 cloud spacings from the cloud (`bench/floaters.py`):

| Seed points | Budget | Held-out PSNR | Splats kept | Training | Peak memory | Stray |
|---|---|---|---|---|---|---|
| 2,600,000 | 2,600,000 | 22.39 | 563,445 | 36 s | 7.0 GiB | 2.6 % |
| 1,300,000 | 2,600,000 | 22.60 | 675,394 | 25 s | 7.0 GiB | 10.6 % |
| 650,000 | 2,600,000 | 22.51, 22.41 | 657,195 | 23 to 41 s | 7.0 GiB | 9.8 % |
| 325,000 | 2,600,000 | 22.54 | 610,045 | 20 s | 7.0 GiB | 11.1 % |
| 81,250 | 2,600,000 | 22.56 | 564,045 | 26 s | 6.9 GiB | 11.7 % |
| 650,000 | 1,300,000 | 22.58 | 660,271 | 22 s | 6.0 GiB | 11.0 % |
| 650,000 | 812,500 | 22.45 | 531,109 | 22 s | 5.6 GiB | 8.9 % |
| 1,300,000 | 1,300,000 | 22.47 | 542,954 | 27 s | 6.0 GiB | 3.1 % |
| 650,000 | 650,000 | 22.47 | 430,504 | 16 s | 5.5 GiB | 4.2 % |
| 325,000 | 325,000 | 22.52 | 284,617 | 14 s | 5.1 GiB | 3.9 % |

The score does not move. What moves is the stray share, and only on whether the budget leaves room to add splats. The 55-view set at 1016x736 says the same: seeded from its 24,000 sparse points 25.19 and 25.44 with 9.9 % stray, from its 404,557 dense points with the preset's budget 25.17 and 25.08 with 5.5 %, and from the same points with a budget of 404,557 it scored 25.63 with 1.9 % stray and 246,800 splats in place of 623,000.

**Steps.** The same 463-view set, 650,000 seed points, 405 views trained on:

| Steps | Held-out PSNR | On trained views | Training |
|---|---|---|---|
| 3,000 | 22.51 | 22.94 | 23 to 41 s |
| 6,000 | 23.76 | 24.46 | 41 s |
| 12,000 | 24.38 | 25.51 | 84 s |
| quality+, until it converged | 24.53 | 25.74 | 220 s |

What these do not show: a third dataset, larger training sizes on the 463-view set, more steps than 12,000, or how any of it looks from a viewpoint off the camera path, which is where stray splats are seen and held-out PSNR is blind.

To run them: `bench/sweep.py` trains one staged scene (`--keep-stage`) at several settings and records time, memory and the scores; `bench/eval_ply.py` scores one splat; `bench/thin_seed.py` and `bench/floaters.py` are above. All four run in the trainer's Python and take their paths as arguments.

## Where it looks for things

In this order: a path you gave (flag, then environment variable), beside `vperf-gs`, a sibling source checkout, then `PATH`. A path you gave that does not exist is an error; it is never quietly replaced.

| Thing | Flag | Environment | Otherwise |
|---|---|---|---|
| perf-gs source | `--engine` | `VPERFGS_ENGINE` | `engine/` or `perf-gs/` beside the executable or up to four folders above it |
| Python | `--python` | `VPERFGS_PYTHON` | `.venv` in the perf-gs checkout, `python/` beside the executable, `PATH` |
| COLMAP | `--colmap` | `VPERFGS_COLMAP` | `PATH`. Only needed for a fisheye or another lens model OpenCV does not share |

Setting up the trainer once:

```
git clone --depth 1 https://github.com/electronicarts/perf-gs
cd perf-gs
python -m venv .venv
.venv\Scripts\python -m pip install -e .        (Linux, macOS: .venv/bin/python)
```

## Conventions

- stdout: the path of the splat, one line, on success. Nothing else.
- stderr: everything else, prefixed `[vperf-gs]`. The trainer's own output goes there too.
- exit code: 0 on success, 1 on any failure.
- No dependencies beyond the Rust standard library.

## Status

Early. What has been run, on one Windows machine with an RTX 4060 Ti:

- a 56-view dvlt export and a 6-view one, trained end to end;
- a 55-view Spirula dataset with an OPENCV camera, undistorted both ways and trained from its sparse points and from its dense cloud;
- a 463-view and a 307-view Spirula dataset of 24 MP photos from several cameras, undistorted here and trained from their dense clouds;
- the benchmarks above;
- `--holdout`, `--check`, `--plan`, `--json`, and options passed through after `--`.

The rules in [What it decides](#what-it-decides) rest on two datasets. They are where the evidence points, not settled.

What it does not do:

- **It is a driver, not a port.** The trainer is Python and Slang running on Vulkan or Direct3D 12 through SlangPy, and it has to be installed (above). There is no first-run fetch yet. A build with no Python would mean carrying about 1,200 lines of orchestration into Rust and keeping the Slang shaders; that is a decision of its own.
- **Camera poses are used as given.** The trainer has no pose or lens refinement, so a splat is only as sharp as its poses. Images stored at a different rotation from their poses are not detected either: see [Benchmarks](#benchmarks).
- **Masks are not used.** A Spirula dataset's `masks/` is reported and left out; the trainer only knows an image's own alpha channel.
- **Spherical cameras are refused**, and a fisheye loses its outer field of view when undistorted. Spirula Studio trains both as they are.
- **Linux and macOS are untested.** It builds from the same source and the trainer supports both.
- The `ultrafast` preset fetches a blue-noise table from GitHub on first use, into `.stbn/` in the output folder.

To do:

- **Bake the mip filter.** Fold `filter_3D` into each splat's scales and opacity (the way Mip-Splatting's own fused export does) and write a plain 3DGS PLY, so a viewer that ignores the property draws the splat as it was trained.
- Warn when a dataset's images do not match its poses, by comparing the colours of its 3D points with the pixels they project to.
- Check the rules on more datasets, at larger training sizes, and from viewpoints off the camera path.
- Fetch and set up the trainer on first run.

## Build

```
cargo build --release
cargo test
```

## Licences

vperf-gs is Apache-2.0. perf-gs is Electronic Arts', under the BSD 3-Clause licence, and is run as a separate program, not included here. COLMAP is BSD-licensed and likewise separate.
