#!/usr/bin/env python3
"""
Renders a synthetic photo of apples and oranges WITH ground-truth boxes, for testing only.
Hard cases on purpose: touching pairs, a fruit
partly hidden behind another, shadows, uneven light, and two decoys that must NOT be
found: a red cup (apple colour, wrong shape) and a lemon (orange-ish colour, wrong shape).

Writes <out>.jpg, <out>_gt.json, <out>_exemplars.json (one apple box, one orange box)
"""
import argparse
import json
import os

import cv2
import numpy as np

W, H = 1600, 1200


def wood(rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grain = np.sin((xx * 0.012 + 3 * np.sin(yy * 0.004) + rng.normal(0, 0.02, (H, W))) * 6.0)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 4)
    v = 0.75 + 0.08 * grain + 0.06 * noise
    base = np.array([62, 108, 158], np.float32)       # warm wood, BGR
    img = v[..., None] * base
    light = 1.15 - 0.45 * ((xx - 350) ** 2 + (yy - 250) ** 2) ** 0.5 / 1900  # window at top-left
    return img * light[..., None]


def sphere_patch(r, rng, kind):
    """Returns (colour patch, alpha) for a shaded fruit of radius r centred in a 2.4r box."""
    s = int(2.4 * r)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    dx, dy = (xx - s / 2) / r, (yy - s / 2) / r
    th = np.arctan2(dy, dx)
    if kind == "apple":
        rr = 1 + 0.045 * np.cos(2 * th + rng.uniform(0, 6)) + 0.03 * np.sin(3 * th + rng.uniform(0, 6))
    elif kind == "lemon":
        rr = 1 / np.sqrt((np.cos(th) / 1.0) ** 2 + (np.sin(th) / 0.72) ** 2)
        rr *= 1 + 0.18 * np.maximum(0, np.cos(th)) ** 12 + 0.18 * np.maximum(0, -np.cos(th)) ** 12
    else:
        rr = 1 + 0.012 * np.sin(5 * th + rng.uniform(0, 6))
    d = np.sqrt(dx ** 2 + dy ** 2) / rr
    alpha = np.clip((1.0 - d) * r / 1.5, 0, 1)
    nz = np.sqrt(np.clip(1 - d ** 2, 0, 1))
    L = np.array([-0.45, -0.55, 0.70])
    lam = np.clip(dx / rr * L[0] + dy / rr * L[1] + nz * L[2], 0, 1)
    shade = 0.30 + 0.85 * lam
    spec = np.clip(dx / rr * L[0] + dy / rr * L[1] + nz * L[2], 0, 1) ** 40
    if kind == "apple":
        base = np.array(rng.choice([[38, 30, 172], [32, 26, 142], [45, 50, 185]]), np.float32)
        streak = cv2.resize(rng.normal(0, 1, (1, 24)).astype(np.float32), (s, s), interpolation=cv2.INTER_CUBIC)
        streak = np.clip(np.sin(th * 9 + 2 * streak), 0, 1) * (0.35 * d)
        yellow = np.array([40, 160, 215], np.float32)
        col = base * (1 - streak[..., None] * 0.6) + yellow * (streak[..., None] * 0.6)
        top = np.clip(1 - np.hypot(dx, dy + 0.2) * 2.2, 0, 1)[..., None]
        col = col * (1 - 0.5 * top) + np.array([50, 150, 160], np.float32) * 0.5 * top
        spec_k = 0.75
    elif kind == "orange":
        base = np.array(rng.choice([[18, 118, 238], [25, 135, 245]]), np.float32)
        dimple = cv2.GaussianBlur(rng.normal(0, 1, (s, s)).astype(np.float32), (0, 0), 1.1) * 0.10
        col = base[None, None, :] * (1 + dimple[..., None])
        spec_k = 0.35
    else:  # lemon
        col = np.full((s, s, 3), (35, 205, 235), np.float32)
        spec_k = 0.5
    col = col * shade[..., None] + 255 * spec_k * spec[..., None]
    if kind == "apple":  # stem
        c = s // 2
        cv2.line(col, (c, int(c - 0.15 * r)), (int(c + 0.08 * r), int(c - 0.42 * r)), (20, 45, 70),
                 max(2, int(r * 0.06)), cv2.LINE_AA)
    if kind == "orange":
        cv2.circle(col, (s // 2 + int(0.1 * r), s // 2 - int(0.1 * r)), max(2, int(r * 0.05)), (20, 90, 160), -1)
    return col, alpha


def paste(img, patch, alpha, cx, cy):
    s = patch.shape[0]
    x0, y0 = int(cx - s / 2), int(cy - s / 2)
    sl = (slice(y0, y0 + s), slice(x0, x0 + s))
    a = alpha[..., None]
    img[sl] = img[sl] * (1 - a) + patch * a
    m = np.zeros((H, W), np.uint8)
    m[sl] = (alpha > 0.5).astype(np.uint8) * 255
    return m


def shadow(img, cx, cy, rx, ry):
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (int(cx + 0.22 * rx), int(cy + 0.28 * ry)), (int(rx * 1.02), int(ry * 0.95)), 0, 0, 360, 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), rx * 0.18)
    img *= (1 - 0.45 * m)[..., None]


def red_cup(img, cx, cy):
    """A red plastic cup seen from the side: apple colour, cup shape."""
    pts = np.float32([[-60, -95], [60, -95], [45, 95], [-45, 95]]) + [cx, cy]
    shadow(img, cx, cy, 70, 100)
    cv2.fillPoly(img, [pts.astype(np.int32)], (40, 35, 175), cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(cy - 95)), (60, 14), 0, 0, 360, (225, 225, 230), -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(cy - 95)), (52, 10), 0, 0, 360, (30, 25, 120), -1, cv2.LINE_AA)
    cv2.line(img, (int(cx - 30), int(cy - 70)), (int(cx - 24), int(cy + 80)), (120, 120, 235), 6, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Synthetic apples-and-oranges photo with ground truth (testing only)")
    ap.add_argument("--out", default="synthetic_fruit",
                    help="path WITHOUT extension: writes <out>.jpg, <out>_gt.json, <out>_exemplars.json")
    ap.add_argument("--seed", type=int, default=3, help="random seed (default 3, the photo in docs/)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    img = wood(rng)

    # (kind, cx, cy, r): touching apple pair, touching orange trio, apple touching orange,
    # one apple partly behind an orange, a few on their own
    fruits = [("apple", 300, 330, 92), ("apple", 300 + 92 + 88, 345, 88),
              ("orange", 760, 300, 96), ("orange", 760 + 96 + 90, 290, 90), ("orange", 805, 300 + 168, 88),
              ("apple", 1230, 380, 95), ("orange", 1230 + 95 + 92, 395, 92),
              ("apple", 420, 820, 96), ("orange", 560, 760, 100),
              ("apple", 1010, 850, 90)]
    decoys = [("cup", 1370, 860), ("lemon", 220, 1000, 80)]

    for f in fruits:
        shadow(img, f[1], f[2], f[3], f[3])
    for d in decoys:
        if d[0] == "lemon":
            shadow(img, d[1], d[2], d[3], d[3] * 0.72)
    red_cup(img, decoys[0][1], decoys[0][2])
    masks = []
    for kind, cx, cy, r in fruits + [("lemon", decoys[1][1], decoys[1][2], decoys[1][3])]:
        patch, alpha = sphere_patch(r, rng, kind)
        m = paste(img, patch, alpha, cx, cy)
        for prev in masks:                       # later fruit hides earlier ones
            prev["mask"][m > 0] = 0
        masks.append({"label": kind, "mask": m})

    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    img += rng.normal(0, 4, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    open(args.out + ".jpg", "wb").write(enc.tobytes())

    gt = []
    for m in masks:
        x, y, w, h = cv2.boundingRect(m["mask"])
        gt.append({"label": m["label"], "box": [x, y, w, h]})
    gt.append({"label": "cup", "box": [1370 - 62, 860 - 110, 124, 205]})
    json.dump(gt, open(args.out + "_gt.json", "w"), indent=2)
    ex = [{"label": "apple", "box": gt[9]["box"]}, {"label": "orange", "box": gt[2]["box"]}]
    json.dump(ex, open(args.out + "_exemplars.json", "w"), indent=2)
    print(f"wrote {args.out}.jpg: {sum(g['label'] == 'apple' for g in gt)} apples, "
          f"{sum(g['label'] == 'orange' for g in gt)} oranges, decoys: cup, lemon")


if __name__ == "__main__":
    main()
