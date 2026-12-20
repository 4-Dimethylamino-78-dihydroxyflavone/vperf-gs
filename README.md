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

## On a machine that has nothing

On 64-bit Windows 10 or 11 with a graphics driver, `vperf-gs.exe` alone is enough. Where it finds no working trainer it sets one up on the first run: the plan says so, with the size, before Enter. That is 398 MB to download and 0.6 GB on disk, and another 128 MB and 0.3 GB for COLMAP when a lens needs it. It goes into `runtime/` beside the executable, or `.cache/v-tools` in the user's folder when that cannot be written to or its path is too long (Windows allows 260 characters, which leaves 110 for the executable's folder); nothing is installed, and a Python the machine has is left as it is.

```
vperf-gs --fetch                   make runtime/ beside the executable complete now, COLMAP too, and exit
vperf-gs --fetch -p ultrafast      and the noise table only that preset uses (NVIDIA's, for non-commercial use)
vperf-gs --fetch --plan            only list the files and where each is published
vperf-gs <dataset> --no-fetch      download nothing: use what is there, or say what is missing (or V_NO_FETCH=1)
```

After `--fetch`, the executable and its `runtime/` folder copied together need no network on the next machine. It fills that folder even where this machine already has a trainer, a COLMAP or a Python elsewhere; an ordinary run brings only what it needs and does not find, so a folder is not complete because vperf-gs ran in it once. The noise table is in it only after `--fetch -p ultrafast`. Every file but the noise table, which the trainer fetches with its own downloader, is pinned by size and SHA-256. `V_FETCH_FROM` names a folder, or the address of one, to take the files from instead of the network.

Files can also be put into `runtime/` by hand, under the names `--fetch --plan` lists. They are checked like downloaded ones, a damaged one is deleted and fetched again, and with downloading turned off they are used all the same: only what is absent is refused, by name.

## What it takes

Any folder with a COLMAP model in it. The model is looked for in `sparse/0`, `colmap/sparse/0`, `sparse`, `colmap/sparse`, `colmap` and the folder itself, text or binary; the images in `images/` beside it, or wherever `--images` says.

| Written by | Layout | Model | Cameras |
|---|---|---|---|
| dvlt (`-f colmap`) | `<out>/colmap/sparse/0` + `<out>/colmap/images` | text, no 2D points | one PINHOLE per image |
| Spirula Studio (`spirula sfm auto`, or the dataset screen) | `<ws>/sparse/0` + `<ws>/images`, and a dense cloud in `<ws>/dense/` once densified (`roma.ply`, or the latest finished `<date>_<time>_<preset>.ply`) | binary | one OPENCV by default; fisheye and spherical possible |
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
3. Finds the trainer, and COLMAP when a lens needs it; says what it will download when they are nowhere, and names anything missing that it cannot.
4. Compares the memory the system can still hand out with what the run is likely to take.
5. Stages the scene in `<output>/stage`: the registered images, hard-linked (copied across volumes) or undistorted at the training size, a binary `sparse/0` whose cameras are all PINHOLE, and the dataset's depth maps taken through the same lens when they are used. The dataset itself is never written to.
6. Measures the staged scene and sets how far the trainer may move a splat in a step ([below](#what-it-decides)).
7. Runs the trainer as its own process, printing the command and writing it to `run.txt` with the plan, its exit code and time.
8. Moves the splat to `<output>/splat.ply` and the trainer's own files to `<output>/train`, and removes the stage.

## What it decides

Each rule is a named constant in `src/plan.rs` with the measurement behind it, and each has a flag that overrides it. The measurements are in [Benchmarks](#benchmarks).

| What | Rule | Why | Flag |
|---|---|---|---|
| Image size | The smallest of 1, 1/2, 1/4, 1/8 that brings the long side to 2048 px or under | Held-out quality was level from 1016 px to 2711 px; memory and time were not | `-r` |
| Seed points | The dataset's dense cloud when it has one, thinned evenly to half the preset's budget at most | Quality was level from 81,000 seed points to 2,600,000; a larger seed costs time and memory and is mostly pruned | `--points`, `--seed-points` |
| Splat budget | With a dense seed, the seed's own count, so the trainer can add splats only where it has pruned. Otherwise the preset's | Splats the trainer adds are where the stray ones come from: 3 to 4 % of the splats far from any surface with no room to grow, 9 to 12 % with any | `--max-splats` |
| Steps | 30 for each view trained on, when that is more than the preset's 3,000 (at most 30,000) | 405 views at 3,000 steps scored 22.5 dB; at 12,000, 24.4 dB | `--iters` |
| Sort buffer | 16 splat-tile pairs a pixel, when that is more than the trainer's own | The peak measured was 12 a pixel | `-- --max-sort-pairs N` |
| Depth maps | Used at a weight of 0.5, when the dataset has them (`depths/`) and the trainer has the depth loss | Floating splats fell from 3.3 % to 2.4 % on a walk along a wall and from 0.51 % to 0.23 % around a book, the held-out score level on both; a step takes about a tenth longer | `--depth-weight` |
| Position step | The trainer's own while the camera path's radius is within 1.5 times the distance from the cameras to what they see; past that, cut in proportion, to a tenth at most | The trainer sizes the step from the path alone. On a walk along a wall the path was 5.2 distances across and 16 % of the splats ended in mid-air; 3.8 % with the step at a third | `--step-scale` |

Then it is made to fit. If the run would take more than 85 % of the memory that is free, it gives things up in the order the benchmarks found them cheap: image size down to a 960 px long side, then the splat budget down to 1,000,000, then image size again. What it gave up is one line in the plan:

```
[vperf-gs] fit      1/8 size in place of 1/4 to fit: 9.1 GiB are free to commit and the first choice needs about 11.7
```

### Undistorting

A lens with more than half a pixel of distortion is remapped to a pinhole before training. For the lens models OpenCV shares with COLMAP (SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV) this is done by a short script (`src/undistort.py`, written beside the run) in the trainer's own Python, which already has OpenCV: each JPEG is decoded at the half, quarter or eighth the training needs and remapped on every core. 463 views of 24 MP take about 30 s at an eighth of their size; COLMAP's undistorter, which decodes and resamples every image at full size, took 77 s for 55 views of 12 MP. The pinhole is the widest view through the same optical centre that needs no pixel from outside the photo, and the model's 2D points are moved with it. Fisheye and the other models go to COLMAP's `image_undistorter` (`--undistort colmap` forces it).

### Depth maps

A Spirula Studio dataset carries a depth map for each view in `depths/`, made by a single-image depth network: right up to a scale and a shift of its own. They join the training at `--depth-weight` (0.5 unless given; 0 leaves them out). The trainer renders each splat's depth beside its colour and is charged for one minus the correlation between that render and the view's map, over the pixels that have both; a correlation needs no scale or shift fitted. The maps go through the lens with the photos, taking the nearest value so an edge stays an edge and a hole a hole, and are kept at their own resolution: 268 of them took 0.19 GiB on the GPU.

The loss is not in the published perf-gs. `perf-gs-depth.patch`, which comes with vperf-gs, adds it to commit `87f287f`: the trainer vperf-gs sets up has it, a checkout of your own needs it applied (see [Where it looks for things](#where-it-looks-for-things)). vperf-gs looks for `src/trainer/data/depth.py` in the checkout, and without it trains as before and says in one line that the maps were not used. The same line appears with `--undistort colmap`, since COLMAP's undistorter does not remap the maps. What the maps bought is in [Benchmarks](#benchmarks).

## Output

```
<output>/splat.ply    the trained splat (3DGS PLY with one more property, see below)
<output>/run.txt      the plan and every command that ran, its environment, exit code and time
<output>/undistort.py, undistort.json    the remap that ran, when the lens needed one
<output>/train.py     what started the trainer, when its position step was cut
<output>/train/       the trainer's config.json, log.jsonl, densify_log.jsonl, errors.log
                      and test_psnr.json when --holdout was given
```

The trainer applies Mip-Splatting's 3D filter, on by default, and stores it per splat as a `filter_3D` property with a `trainer mip_kernel_size_v1` comment in the header. A viewer that does not read that property draws the splats without the filter: a little sharper and more prone to shimmer than they were trained.

An output folder that already holds a splat is never overwritten. One left by a run that did not finish is cleared and reused, if `run.txt` shows vperf-gs made it.

`--json <path>` writes the dataset report and the result for a caller that reads a verdict instead of a log:

```jsonc
{
  "tool": "vperf-gs", "version": "0.3.0",
  "dataset": "...", "kind": "dvlt",           // dvlt | spirula | colmap
  "model_dir": "...", "format": "text", "image_dir": "...",
  "views": 56, "images_found": 56, "cameras": 56,
  "camera_models": {"PINHOLE": 56}, "points": 311170,
  "dense_points": null,                       // points in the dataset's dense cloud, when there is one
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

**Splats in mid-air.** Held-out views sit on the camera path, where a splat hanging in front of a surface is hidden by it, so PSNR does not see them. `bench/freespace.py` does: it draws a dense cloud of the scene into a depth map for 48 of the views, and counts a splat as floating when it sits more than a tenth of the depth in front of the surface in at least two views and a quarter of those that see it. 307 photos taken walking along a low wall, 756x504, 1,000,000 seed points with a budget to match, 8,040 steps:

| Position step | Floating | Held-out PSNR |
|---|---|---|
| The trainer's own | 16.4 % | 21.12 |
| x0.33 | 3.8 % | 21.23 |
| x0.1 | 1.9 % | 21.20 |
| x0.29, as vperf-gs sets it for this path | 3.4 % | 21.21 |

The trainer moves a splat by a share of the camera path's radius each step, and this path is 5.2 times as long as the cameras stand from the wall. Spirula Studio, which sizes the step from the distance to the camera, left 0.2 to 0.35 % floating on the same photos. What did not move the share: opacity and scale regularizers (16.4 %), the trainer's per-image exposure model (15.5 %), its L2 loss term (14.1 %). Sets taken around an object, where the path is 1.4 to 1.7 distances across, were level at a third of the step: 24.18 and 24.05 on the 463-view set, 25.89 and 25.98 on the 55-view one.

**Depth maps.** The same set and settings, with the dataset's depth maps at three weights:

| `--depth-weight` | Floating | Of the opacity | Held-out PSNR |
|---|---|---|---|
| 0 | 3.29 % | 1.54 % | 21.27 |
| 0.5 | 2.43 % | 1.18 % | 21.21 |
| 2 | 2.18 % | 1.19 % | 21.12 |

A quarter to a third fewer, and then it levels off, far from Spirula Studio's 0.2 to 0.35 %. The render agreed with the maps at a correlation of 0.93 to 0.99 a view with the floating splats in it. The 244 photos around a book, at 2016x1512: 0.51 % floating and 28.69 dB without the maps, 0.23 % and 28.79 dB at 0.5. A step took 106.5 ms with the maps against 97.2 ms without, measured stage by stage with the same other work on the GPU: a tenth more.

Tried and taken out again: the same idea over 32 and 64 pixel patches, each charged for what a scale and shift fitted in it leave, so that a speck would be most of its patch. It did no better on either set (2.5 % on the walk at the weight that held the score, 0.39 % around the book). Not measured: a weight under 0.5.

244 photos around a book, 1008x756: seeded from the model's 115,498 points with the preset's budget, 2.46 % of the splats floated; from 1,300,000 points of its dense cloud with a budget to match, 0.59 %. Spirula Studio's splat of the same set, trained for 30,000 steps from the same cloud with its depth supervision on, had 0.01 %.

What these do not show: larger training sizes on the 463-view set, more steps than 12,000, or a walk-along set other than the one above.

To run them: `bench/sweep.py` trains one staged scene (`--keep-stage`) at several settings and records time, memory and the scores, and stops a run that takes the system's free memory under 2 GiB; `bench/eval_ply.py` scores one splat; `bench/thin_seed.py`, `bench/floaters.py` and `bench/freespace.py` are above. All five run in the trainer's Python and take their paths as arguments.

## Where it looks for things

In this order: a path you gave (flag, then environment variable), beside `vperf-gs`, a sibling source checkout, `PATH`, then what vperf-gs set up itself in `runtime/` beside the executable or in `.cache/v-tools` in the user's folder. Only when none of these works does it download. A path you gave that does not exist is an error; it is never quietly replaced.

| Thing | Flag | Environment | Otherwise |
|---|---|---|---|
| perf-gs source | `--engine` | `VPERFGS_ENGINE` | `engine/` or `perf-gs/` beside the executable or up to four folders above it |
| Python | `--python` | `VPERFGS_PYTHON` | `.venv` in the perf-gs checkout, `python/` beside the executable, `PATH` |
| COLMAP | `--colmap` | `VPERFGS_COLMAP` | `PATH`, then its own. Only needed for a fisheye or another lens model OpenCV does not share |

What it sets up is perf-gs at commit `87f287f` with the patch below applied, Python 3.11 and the packages in `src/requirements.txt`, and Microsoft's C++ runtime, which SlangPy and COLMAP want and a clean Windows lacks; COLMAP is 4.2.1 without CUDA. Nothing in it depends on where it is, so the folder can be moved or copied.

To set the trainer up by hand, which is the only way on Linux and macOS:

```
git clone https://github.com/electronicarts/perf-gs
cd perf-gs
git checkout 87f287f
git apply <path to>\perf-gs-depth.patch          (optional: the depth loss, and Direct3D 12 below)
python -m venv .venv
.venv\Scripts\python -m pip install -e .        (Linux, macOS: .venv/bin/python)
```

`perf-gs-depth.patch` is in the release zip and in `patches/` of the source. It is a change to perf-gs, which is Electronic Arts' and under its own licence (BSD 3-Clause, `LICENSE` in that checkout); the patch is offered under the same terms. Besides the depth loss it corrects one thing in the trainer: on Direct3D 12 it chose 64-bit atomic counters whenever the device listed them, but they compile only at Shader Model 6.6, which Windows 10 reaches through an SDK that Direct3D loads only from the drive Python is on (and with Developer Mode on). With Python on `C:` and the trainer on `D:`, `--backend d3d12` failed in the shader compiler; patched, it falls back to the 32-bit counters the trainer already has. Vulkan, the default, was never affected.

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
- the depth loss on a 307-view and a 244-view Spirula dataset on Vulkan, and a 2,000-step run of the second at 1008x756 on Direct3D 12 with the 32-bit counters (27.96 dB held out and 0.32 % floating, against 28.10 dB and 0.42 % for the same run on Vulkan);
- `--holdout`, `--check`, `--plan`, `--json`, and options passed through after `--`.

The rules in [What it decides](#what-it-decides) rest on two to four datasets each. They are where the evidence points, not settled.

What it does not do:

- **It is a driver, not a port.** The trainer is Python and Slang running on Vulkan or Direct3D 12 through SlangPy, which is why a first run downloads a Python (above). A build with no Python would mean carrying about 1,200 lines of orchestration into Rust and keeping the Slang shaders; that is a decision of its own.
- **Camera poses are used as given.** The trainer has no pose or lens refinement, so a splat is only as sharp as its poses. Images stored at a different rotation from their poses are not detected either: see [Benchmarks](#benchmarks).
- **Depth maps need the patched trainer, and normal maps are not used at all.** The depth loss took away a quarter to a half of the floating splats, not the nine tenths that separate this trainer from Spirula Studio on a walked scene. Spirula Studio also fits a correction to each map as it trains, which is not done here.
- **Masks are not used.** A Spirula dataset's `masks/` is reported and left out; the trainer only knows an image's own alpha channel.
- **Spherical cameras are refused**, and a fisheye loses its outer field of view when undistorted. Spirula Studio trains both as they are.
- **Linux and macOS are untested.** It builds from the same source and the trainer supports both.
- The `ultrafast` preset makes the trainer fetch a blue-noise table from GitHub on first use, into `.stbn/` in the perf-gs folder. It is NVIDIA's, for non-commercial use.
- **The self-made set-up has not been run on a second machine.** It was tested from an empty folder with an empty user profile and only Windows' own folders on `PATH`, on the machine above.

To do:

- **Bake the mip filter.** Fold `filter_3D` into each splat's scales and opacity (the way Mip-Splatting's own fused export does) and write a plain 3DGS PLY, so a viewer that ignores the property draws the splat as it was trained.
- Warn when a dataset's images do not match its poses, by comparing the colours of its 3D points with the pixels they project to.
- Check the rules on more datasets and at larger training sizes.
- Turn on the trainer's per-image exposure model (`-- --ppisp`) when a set's exposure varies: on the walk-along set it added about 0.35 dB once each render's colour was matched to its photo.

## Build

```
cargo build --release
cargo test
```

## Licences

vperf-gs is Apache-2.0. perf-gs is Electronic Arts', under the BSD 3-Clause licence, and is run as a separate program, not included here. What a first run downloads comes from its publishers under their own terms, which are printed with each file: plyfile and parts of COLMAP are under the GPL. `patches/perf-gs-depth.patch` is a change to perf-gs and carries lines of it for context: it is under perf-gs's licence, not Apache-2.0. COLMAP is BSD-licensed and likewise separate.
