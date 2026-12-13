#!/usr/bin/env python3
"""Produce a local Sight pinhole/Brown-Conrady lens profile from checkerboard photos."""
import argparse
from pathlib import Path
import math
import cv2
import numpy as np

def board_points(cols, rows, square_m):
    if not 3 <= cols <= 20 or not 3 <= rows <= 20 or not math.isfinite(square_m) or not 0 < square_m <= 1:
        raise ValueError("invalid board: specify inner corners and square side in meters")
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return obj

def detect(gray, cols, rows):
    if gray.ndim != 2:
        raise ValueError("expected grayscale image")
    ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
    return corners.astype(np.float32).reshape(-1, 1, 2) if ok else None

def fit(size, obj, views):
    w, h = size
    if not 8 <= w <= 8192 or not 8 <= h <= 8192:
        raise ValueError("unsupported calibration image dimensions")
    distinct = []
    for view in views:
        if view.shape != (len(obj), 1, 2) or not np.isfinite(view).all():
            raise ValueError("invalid checkerboard observations")
        if any(np.sqrt(np.mean((view - old)**2)) < 3 for old in distinct):
            continue
        distinct.append(view.astype(np.float32))
    if len(distinct) < 8:
        raise ValueError("need at least eight distinct complete checkerboard views")
    rms, k, d, _, _ = cv2.calibrateCamera([obj] * len(distinct), distinct, size, None, None)
    d = np.asarray(d).flatten()[:5]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    profile = [w, h, fx, fy, cx, cy, *d.tolist()]
    if not np.isfinite(profile).all() or not math.isfinite(rms) or rms > 1.5:
        raise ValueError(f"poor reprojection fit (RMS {rms:.3f} px); retake diverse views")
    if not (.1*w <= fx <= 10*w and .1*h <= fy <= 10*h and 0 <= cx < w and 0 <= cy < h):
        raise ValueError("implausible pinhole intrinsics")
    if len(d)!=5 or any(abs(v) > (.25 if i in (2,3) else 2) for i,v in enumerate(d)):
        raise ValueError("distortion exceeds supported pinhole profile bounds")
    return profile, float(rms)

def save(path, profile):
    with Path(path).open("x", encoding="ascii") as output:
        output.write("SIGHT_CAMERA_V1 " + " ".join(format(v, ".12g") for v in profile) + "\n")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--columns", type=int, required=True, help="inner checkerboard columns")
    p.add_argument("--rows", type=int, required=True, help="inner checkerboard rows")
    p.add_argument("--square-m", type=float, required=True, help="physical square side in meters")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if len(args.images) > 100:
        p.error("use 8–100 diverse photos")
    if args.output.exists():
        p.error("output already exists")
    obj = board_points(args.columns, args.rows, args.square_m)
    size = None
    views = []
    for path in args.images:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("unreadable image: " + str(path))
        shape = (image.shape[1], image.shape[0])
        if not 8 <= shape[0] <= 8192 or not 8 <= shape[1] <= 8192:
            raise ValueError("unsupported dimensions: " + str(path))
        if size is not None and shape != size:
            raise ValueError("all photos must have the same dimensions")
        size = shape
        corners = detect(image, args.columns, args.rows)
        if corners is None:
            print("No complete board:", path)
            continue
        views.append(corners)
    if size is None:
        raise ValueError("no images")
    profile, rms = fit(size, obj, views)
    save(args.output, profile)
    print(f"Detected {len(views)} boards; reprojection RMS {rms:.3f} pixels; saved {args.output}")
    print("Inspect correction on independent photos. Low reprojection error alone is not a camera accuracy guarantee.")

if __name__ == "__main__":
    main()
