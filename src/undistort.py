"""Remaps images through their lens model to pinhole images. Written and run by vperf-gs.

    python undistort.py undistort.json

The job file names the image folder, the output folder, each camera's lens
(OpenCV's own coefficients) and the pinhole it becomes, and each image's
camera. JPEGs are decoded at a half, quarter or eighth where the output is
that much smaller, which is most of why this is quick. Needs only OpenCV and
NumPy, which the trainer already has.

Where the job names a folder of depth maps, each view's map (its image's name
with .png) goes through the same lens, to the same pinhole at the map's own
resolution or the image's, whichever is smaller. A depth takes the nearest
value where a photo is blended: a blend across an edge is a depth nothing is
at, and 0 means no value.
"""

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

job = json.load(open(sys.argv[1], encoding="utf-8"))
cameras = {c["id"]: c for c in job["cameras"]}
maps, lock = {}, threading.Lock()


def remap_tables(camera, width, height, size=None, kind=cv2.CV_16SC2):
    """Where each output pixel comes from in a source of this size. `size` is the output's,
    when it is not the camera's own: the same pinhole at another resolution."""
    size = tuple(size or camera["size"])
    key = (camera["id"], width, height, size, kind)
    with lock:
        if key not in maps:
            sx, sy = width / camera["width"], height / camera["height"]
            fx, fy, cx, cy = camera["k"]
            # COLMAP puts a pixel's centre at +0.5, OpenCV at +0.
            source = np.array([[fx * sx, 0, cx * sx - 0.5], [0, fy * sy, cy * sy - 0.5], [0, 0, 1]])
            kx, ky = size[0] / camera["size"][0], size[1] / camera["size"][1]
            fx, fy, cx, cy = camera["new_k"]
            pinhole = np.array([[fx * kx, 0, cx * kx - 0.5], [0, fy * ky, cy * ky - 0.5], [0, 0, 1]])
            maps[key] = cv2.initUndistortRectifyMap(source, np.array(camera["dist"]), None, pinhole, size, kind)
        return maps[key]


def depth(name, camera):
    """The view's depth map through its lens, where the dataset has one."""
    stem = os.path.splitext(os.path.basename(name))[0] + ".png"
    source = os.path.join(job["depths"], stem)
    if not os.path.isfile(source):
        return
    values = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if values is None or values.ndim != 2:
        raise OSError(f"cannot read {source} as a one-channel depth map")
    out_w, out_h = camera["size"]
    keep = min(1.0, values.shape[1] / out_w, values.shape[0] / out_h)
    size = (max(1, round(out_w * keep)), max(1, round(out_h * keep)))
    # Float tables: the packed ones keep a pixel's whole part, which for the nearest value is half a pixel off.
    table = remap_tables(camera, values.shape[1], values.shape[0], size, cv2.CV_32FC1)
    flat = cv2.remap(values, table[0], table[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    ok, encoded = cv2.imencode(".png", flat)
    if not ok:
        raise OSError(f"cannot encode the depth map of {name}")
    encoded.tofile(os.path.join(job["depths_out"], stem))


def one(entry):
    name, camera = entry["name"], cameras[entry["camera"]]
    out_w, out_h = camera["size"]
    data = np.fromfile(os.path.join(job["images"], name), dtype=np.uint8)  # imread cannot open every Windows path
    flags = cv2.IMREAD_IGNORE_ORIENTATION
    if name.lower().endswith((".jpg", ".jpeg")):
        reduce = max(r for r in (1, 2, 4, 8) if camera["width"] // r >= out_w and camera["height"] // r >= out_h)
        flags |= {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                  4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}[reduce]
    else:
        flags |= cv2.IMREAD_UNCHANGED  # keeps an alpha channel and the bit depth
    image = cv2.imdecode(data, flags)
    if image is None:
        raise OSError(f"cannot decode {name}")
    shrink = min(image.shape[1] // out_w, image.shape[0] // out_h)
    if shrink >= 2:  # sampling a much larger source would alias
        image = cv2.resize(image, (image.shape[1] // shrink, image.shape[0] // shrink), interpolation=cv2.INTER_AREA)
    table = remap_tables(camera, image.shape[1], image.shape[0])
    flat = cv2.remap(image, table[0], table[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    target = os.path.join(job["out"], name)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    extension = os.path.splitext(name)[1]
    quality = [cv2.IMWRITE_JPEG_QUALITY, 95] if extension.lower() in (".jpg", ".jpeg") else []
    ok, encoded = cv2.imencode(extension, flat, quality)
    if not ok:
        raise OSError(f"cannot encode {name}")
    encoded.tofile(target)
    if "depths" in job:
        depth(name, camera)
    return name


images = job["views"]
if "depths" in job:
    os.makedirs(job["depths_out"], exist_ok=True)
done = 0
with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
    for _ in pool.map(one, images):
        done += 1
        if done % max(1, len(images) // 10) == 0 or done == len(images):
            print(f"[undistort] {done} of {len(images)}", flush=True)
