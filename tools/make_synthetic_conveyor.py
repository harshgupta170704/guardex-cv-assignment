#!/usr/bin/env python3
"""
Renders a synthetic CCTV-style conveyor clip WITH ground truth, for testing only.
Every frame is stamped 'SYNTHETIC TEST CLIP' with the clip time, so it is never mistaken
for real footage.

It exists so the counter can be checked against exact answers (true count, true belt speed, true
object speeds) and every hard case can be put in on purpose:
  - fixed camera, off-angle, 720p, sensor noise, JPEG blockiness
  - uneven spacing, two touching pairs (both cross the count line in the default 40 s)
  - one object that slips (moves slower than the belt)
  - the belt slows down, stops for a few seconds, then restarts faster
  - a lamp switching off and back on, flicker, slow daylight drift

Writes: <out>.mp4, <out>_config.json (calibration), <out>_gt.json (ground truth)
"""
import argparse
import json
import math

import cv2
import numpy as np

R = 6.0                      # render px per cm (top-down world)
WORLD_W_CM, WORLD_H_CM = 170, 80
BELT_Y0, BELT_Y1 = 25.0, 55.0
SEG_X0, SEG_X1 = 15.0, 145.0  # calibrated stretch
SEG_Y0, SEG_Y1 = 26.0, 54.0
COUNT_FRAC = 0.6

SPEED_PROFILE = [(0, 16), (9, 16), (11, 9), (15, 9), (16.5, 0), (20, 0), (21.5, 21), (40, 21), (999, 21)]


def belt_speed(t):
    for (t0, v0), (t1, v1) in zip(SPEED_PROFILE, SPEED_PROFILE[1:]):
        if t0 <= t <= t1:
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return SPEED_PROFILE[-1][1]


def stop_window():
    """[start, end] in seconds of the first stretch where SPEED_PROFILE holds the belt at 0."""
    for i, (t0, v0) in enumerate(SPEED_PROFILE):
        if v0 == 0:
            end = t0
            for t1, v1 in SPEED_PROFILE[i + 1:]:
                if v1 != 0:
                    break
                end = t1
            return [float(t0), float(end)]
    return None


def light_gain(t):
    g = 1.0
    if 5.5 <= t < 12.0:
        g = 0.62               # lamp off
    if t >= 26:
        g *= 1.0 + 0.012 * (t - 26)  # daylight creeping in
    return g * (1.0 + 0.02 * math.sin(2 * math.pi * 1.3 * t))


def make_belt_texture(rng, length_cm, plain):
    h, w = int((BELT_Y1 - BELT_Y0) * R), int(length_cm * R)
    if plain:
        tex = np.full((h, w), 68.0) + rng.normal(0, 1.2, (h, w))
    else:
        noise = cv2.GaussianBlur(rng.normal(0, 14, (h, w)).astype(np.float32), (0, 0), 1.6)
        tex = 62 + noise
        for _ in range(int(length_cm * 1.5)):       # scuffs and specks
            x, y = rng.integers(0, w), rng.integers(0, h)
            cv2.circle(tex, (int(x), int(y)), int(rng.integers(1, 3)), float(rng.uniform(85, 120)), -1)
        for x_cm in np.arange(10, length_cm, 37):   # splice seams
            x = int(x_cm * R)
            tex[:, x:x + 3] += 28
    tex = np.clip(tex, 0, 255).astype(np.float32)
    return np.dstack([tex * 1.0, tex * 1.02, tex * 1.05])


def make_world_static(rng):
    H, W = int(WORLD_H_CM * R), int(WORLD_W_CM * R)
    floor = 120 + cv2.GaussianBlur(rng.normal(0, 18, (H, W)).astype(np.float32), (0, 0), 3)
    world = np.dstack([floor * 0.95, floor * 0.98, floor]).astype(np.float32)
    # safety line, rails, a static crate beside the line
    y0, y1 = int(66 * R), int(69 * R)
    world[y0:y1] = (20, 190, 230)
    for x in range(0, W, int(8 * R)):
        world[y0:y1, x:x + int(4 * R)] = (25, 25, 25)
    for a, b in ((22.5, 25.0), (55.0, 57.5)):
        world[int(a * R):int(b * R)] = (165, 165, 160)
        world[int(a * R):int(a * R) + 2] = (210, 210, 205)
    cv2.rectangle(world, (int(120 * R), int(3 * R)), (int(150 * R), int(18 * R)), (70, 110, 150), -1)
    cv2.rectangle(world, (int(120 * R), int(3 * R)), (int(150 * R), int(18 * R)), (40, 60, 90), 3)
    return world


COLOURS = [(90, 140, 190), (225, 225, 220), (175, 95, 40), (45, 45, 200), (60, 150, 60),
           (80, 160, 220), (120, 75, 45), (200, 200, 90)]


def make_objects(rng):
    """Objects are placed in 'belt coordinates' u: x(t) = u + factor * belt_travel(t)."""
    objs = []
    u = -12.0
    i = 0
    group_left = 0      # >0 while building a touching group
    while u > -620:
        kind = ["box", "round", "box", "pouch"][i % 4]
        size = float(rng.uniform(6, 11))
        o = {"id": i + 1, "kind": kind, "u": u, "factor": 1.0, "w": size * (1.3 if kind == "box" else 1.0),
             "h": size, "y": float(rng.uniform(BELT_Y0 + 8, BELT_Y1 - 8)), "angle": float(rng.uniform(-25, 25)),
             "colour": COLOURS[i % len(COLOURS)]}
        if i in (4, 11, 17, 22):
            # start a touching group here: a pair, or at i == 22 a cluster of three. Only the
            # first two pairs reach the count line in a 40 s clip (the third, objects 18/19,
            # is still upstream at the end). For most seeds the loop stops before i == 22
            # (both test clips: textured seed 7, plain seed 11); for about 8 % of seeds the
            # cluster is made and comes into view near the end, without reaching the line
            group_left = 2 if i == 22 else 1
            o["kind"], o["w"] = "round", o["h"]
        objs.append(o)
        i += 1
        if group_left > 0:
            # next object touches this one: round, centres exactly r1 + r2 apart
            r1, r2 = 0.5 * o["w"], 3.75
            dy = float(rng.uniform(-2.0, 2.0))
            nxt_u = o["u"] - math.sqrt((r1 + r2) ** 2 - dy ** 2)
            objs.append({"id": i + 1, "kind": "round", "u": nxt_u, "factor": 1.0, "w": 7.5, "h": 7.5,
                         "y": o["y"] + dy, "angle": 0.0, "colour": COLOURS[(i + 3) % len(COLOURS)]})
            i += 1
            group_left -= 1
            if group_left > 0:   # third member touches the second
                last = objs[-1]
                objs.append({"id": i + 1, "kind": "round", "u": last["u"] - 7.5 * 0.97, "factor": 1.0,
                             "w": 7.5, "h": 7.5, "y": last["y"] - 1.5, "angle": 0.0,
                             "colour": COLOURS[(i + 5) % len(COLOURS)]})
                i += 1
                group_left = 0
            u = objs[-1]["u"]
        if i == 9:                         # this one slips: 80 % of belt speed, give it room
            objs[-1]["factor"] = 0.8
            u -= 110   # room so nothing behind it catches up (they would collide on a real belt)
        # leave a real gap: half of this object + half of the largest next one + clearance
        u -= 0.5 * max(objs[-1]["w"], objs[-1]["h"]) * 1.15 + 7.5 + float(rng.uniform(1, 28))
    return objs


def obj_polygon(o, x_cm):
    if o["kind"] == "round":
        pts = cv2.ellipse2Poly((0, 0), (500, 500), 0, 0, 360, 10).astype(np.float32) / 1000 * o["w"]
    elif o["kind"] == "pouch":
        pts = cv2.ellipse2Poly((0, 0), (700, 450), int(o["angle"]), 0, 360, 10).astype(np.float32) / 1000 * o["h"]
    else:
        pts = cv2.boxPoints(((0, 0), (o["w"], o["h"]), o["angle"])).astype(np.float32)
    return (pts + np.float32([x_cm, o["y"]])) * R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_belt")
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--plain-belt", action="store_true", help="belt with no texture (tests the fallback)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    loop_cm = 300
    tex = make_belt_texture(rng, loop_cm, args.plain_belt)
    static = make_world_static(rng)
    objs = make_objects(rng)
    Hw, Ww = static.shape[:2]
    by0, by1 = int(BELT_Y0 * R), int(BELT_Y1 * R)

    cam_w, cam_h = 1280, 720
    world_px = np.float32([[0, 0], [Ww, 0], [Ww, Hw], [0, Hw]])
    cam_px = np.float32([[300, 70], [1070, 105], [1330, 715], [-60, 640]])
    Hcam = cv2.getPerspectiveTransform(world_px, cam_px)
    yy, xx = np.mgrid[0:cam_h, 0:cam_w]
    vignette = 1.0 - 0.35 * (((xx - cam_w * 0.45) / cam_w) ** 2 + ((yy - cam_h * 0.4) / cam_h) ** 2) * 2.2
    vignette = np.clip(vignette, 0.55, 1.0)[..., None].astype(np.float32)

    noise_bank = [rng.normal(0, 3.5, (cam_h, cam_w, 3)).astype(np.float32) for _ in range(12)]
    writer = cv2.VideoWriter(args.out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (cam_w, cam_h))
    n = int(args.seconds * args.fps)
    travel = 0.0
    count_x = SEG_X0 + COUNT_FRAC * (SEG_X1 - SEG_X0)
    prev_x = {o["id"]: o["u"] for o in objs}
    crossings, belt_gt = [], []
    for f in range(n):
        t = f / args.fps
        if f > 0:
            travel += belt_speed(t - 0.5 / args.fps) / args.fps
        v = belt_speed(t)
        world = static.copy()
        cols = (np.arange(Ww) - int(round(travel * R))) % tex.shape[1]
        world[by0:by1] = tex[:, cols]

        shadow = np.zeros((Hw, Ww), np.float32)
        polys = []
        for o in objs:
            x = o["u"] + o["factor"] * travel
            if prev_x[o["id"]] < count_x <= x:
                crossings.append({"id": o["id"], "t": round(t, 3), "speed_cm_s": round(o["factor"] * v, 3)})
            prev_x[o["id"]] = x
            if -15 < x < WORLD_W_CM + 15:
                p = obj_polygon(o, x)
                polys.append((o, p))
                cv2.fillPoly(shadow, [np.int32((p + np.float32([0.5 * R, 0.8 * R])) * 16)], 1.0,
                             lineType=cv2.LINE_AA, shift=4)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 0.8 * R)
        world *= (1.0 - 0.38 * shadow)[..., None]
        for o, p in polys:
            col = np.array(o["colour"], np.float32)
            cv2.fillPoly(world, [np.int32(p * 16)], col.tolist(), lineType=cv2.LINE_AA, shift=4)
            if o["kind"] == "box":   # a printed label, so boxes are not flat colour
                c = p.mean(axis=0)
                lab = cv2.boxPoints(((float(c[0]), float(c[1])), (o["w"] * R * 0.45, o["h"] * R * 0.35),
                                     o["angle"])).astype(np.float32)
                cv2.fillPoly(world, [np.int32(lab * 16)], (235, 235, 235), lineType=cv2.LINE_AA, shift=4)
            else:                    # highlight on round things
                c = p.mean(axis=0)
                cv2.circle(world, (int(c[0] - o["w"] * R * 0.15), int(c[1] - o["h"] * R * 0.15)),
                           int(o["w"] * R * 0.12), np.minimum(col + 60, 255).tolist(), -1, cv2.LINE_AA)
            cv2.polylines(world, [np.int32(p * 16)], True, (col * 0.6).tolist(), 2, cv2.LINE_AA, shift=4)

        world *= light_gain(t)
        cam = cv2.warpPerspective(world, Hcam, (cam_w, cam_h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(35, 35, 35))
        cam = cv2.GaussianBlur(cam * vignette, (0, 0), 0.9)
        cam += noise_bank[f % len(noise_bank)]
        cam = np.clip(cam, 0, 255).astype(np.uint8)
        _, enc = cv2.imencode(".jpg", cam, [cv2.IMWRITE_JPEG_QUALITY, 45])
        cam = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        ts = f"SYNTHETIC TEST CLIP   t={t:.1f}s"
        cv2.rectangle(cam, (cam_w - 480, 10), (cam_w - 10, 42), (15, 15, 15), -1)
        cv2.putText(cam, ts, (cam_w - 470, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 1, cv2.LINE_AA)
        writer.write(cam)
        if f % int(args.fps / 2) == 0:
            belt_gt.append({"t": round(t, 3), "belt_speed_cm_s": round(v, 3)})
    writer.release()

    seg = np.float32([[SEG_X0, SEG_Y0], [SEG_X1, SEG_Y0], [SEG_X1, SEG_Y1], [SEG_X0, SEG_Y1]]) * R
    quad = cv2.perspectiveTransform(seg.reshape(-1, 1, 2), Hcam).reshape(-1, 2)
    cfg = {"frame_size": [cam_w, cam_h], "belt_quad": [[round(float(x), 1), round(float(y), 1)] for x, y in quad],
           "belt_length_cm": SEG_X1 - SEG_X0, "belt_width_cm": SEG_Y1 - SEG_Y0, "px_per_cm": 5.0,
           "count_line": COUNT_FRAC, "min_object_area_cm2": 6.0, "min_object_size_cm": 2.0,
           "stop_speed_cm_s": 0.6, "fg_k": 3.5, "fg_min_thresh": 9.0, "track_gate_cm": 4.0,
           "coast_seconds": 0.5}
    with open(args.out + "_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    gt = {"fps": args.fps, "seconds": args.seconds, "count": len(crossings), "crossings": crossings,
          "belt": belt_gt, "slipping_object_ids": [o["id"] for o in objs if o["factor"] != 1.0]}
    stop = stop_window()
    if stop is not None:
        gt["stop_window_s"] = stop
    with open(args.out + "_gt.json", "w") as f:
        json.dump(gt, f, indent=2)
    print(f"wrote {args.out}.mp4  ({n} frames), true count = {len(crossings)}")


if __name__ == "__main__":
    main()
