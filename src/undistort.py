"""Remaps images through their lens model to pinhole images. Written and run by vperf-gs.

    python undistort.py undistort.json

The job file names the image folder, the output folder, each camera's lens
(OpenCV's own coefficients) and the pinhole it becomes, and each image's
camera. JPEGs are decoded at a half, quarter or eighth where the output is
that much smaller, which is most of why this is quick. Needs only OpenCV and
NumPy, which the trainer already has.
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


def remap_tables(camera, width, height):
    """Where each output pixel comes from in a source of this size."""
    key = (camera["id"], width, height)
    with lock:
        if key not in maps:
            sx, sy = width / camera["width"], height / camera["height"]
            fx, fy, cx, cy = camera["k"]
            # COLMAP puts a pixel's centre at +0.5, OpenCV at +0.
            source = np.array([[fx * sx, 0, cx * sx - 0.5], [0, fy * sy, cy * sy - 0.5], [0, 0, 1]])
            fx, fy, cx, cy = camera["new_k"]
            pinhole = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
            maps[key] = cv2.initUndistortRectifyMap(source, np.array(camera["dist"]), None, pinhole,
                                                    tuple(camera["size"]), cv2.CV_16SC2)
        return maps[key]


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
    return name


images = job["views"]
done = 0
with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
    for _ in pool.map(one, images):
        done += 1
        if done % max(1, len(images) // 10) == 0 or done == len(images):
            print(f"[undistort] {done} of {len(images)}", flush=True)
