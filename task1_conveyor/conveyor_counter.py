#!/usr/bin/env python3
"""
Task 1: real-time conveyor belt counter.

From one fixed camera it reports, live:
  1. how many objects have passed (each counted once, at a virtual line)
  2. the speed of each object along the belt
  3. the speed of the belt itself

Only OpenCV + NumPy, no neural network, so it runs on a CPU-only edge box.

Usage:
  python conveyor_counter.py --source belt.mp4 --config belt_config.json --out annotated.mp4
  python conveyor_counter.py --source 0 --config belt_config.json            (webcam)
  python conveyor_counter.py --source rtsp://user:pass@ip/stream --config belt_config.json
  python conveyor_counter.py --source belt.mp4 --config belt_config.json --min-object-cm 1 --min-area-cm2 1.5
                                                         (small or thin items: pens, coins)

Lower size limits also count printed marks, splices and seams on the belt as objects: on
the synthetic textured clip (tools/make_synthetic_conveyor.py defaults), --min-object-cm 1
--min-area-cm2 1.5 counts 55 instead of 16.
"""
import argparse
import csv
import json
import os
import time
from array import array
from collections import deque

import cv2
import numpy as np


# --------------------------------------------------------------------------------------
# Geometry: slanted camera view  ->  flat top-down strip of the belt in real units
# --------------------------------------------------------------------------------------
class BeltView:
    """Perspective-corrects the belt.

    In the strip, x runs along the direction of travel and y across the belt, and
    1 cm on the belt is always px_per_cm pixels whatever the camera angle. So a speed
    measured in the strip is a real speed (cm/s), not a pixel speed that depends on
    how far the object is from the camera.
    """

    def __init__(self, quad, length_cm, width_cm, px_per_cm):
        self.px_per_cm = float(px_per_cm)
        self.W = int(round(length_cm * px_per_cm))
        self.H = int(round(width_cm * px_per_cm))
        src = np.float32(quad)
        dst = np.float32([[0, 0], [self.W - 1, 0], [self.W - 1, self.H - 1], [0, self.H - 1]])
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = np.linalg.inv(self.M)
        self.quad = src

    def warp(self, frame):
        return cv2.warpPerspective(frame, self.M, (self.W, self.H), flags=cv2.INTER_LINEAR)

    def to_image(self, pts):
        pts = np.float32(pts).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Minv).reshape(-1, 2)


# --------------------------------------------------------------------------------------
# Foreground: what is an object and what is belt
# --------------------------------------------------------------------------------------
class BeltForeground:
    """Separates objects from the belt surface without a learned background.

    Normal background subtraction (MOG2 etc.) breaks on a conveyor: the belt pattern
    itself moves, and an object sitting on a stopped belt slowly melts into the
    background model. In the top-down strip the belt looks the same all along x, so the
    belt colour of each row is simply the median of that row (object pixels from the
    last frame are replaced by the old estimate first, so a crowded row does not
    drag the median). Anything far from its row's belt colour is an object.

    The model is rebuilt every frame, so a light switching on or off is absorbed in a
    frame or two, and a stopped object never disappears.
    """

    def __init__(self, k=3.5, min_thresh=9.0, l_weight=0.35, open_px=3, mode="rows", chroma_min=20.0):
        self.mode = mode
        self.chroma_min = chroma_min
        self.k = k                    # threshold = k x typical belt noise
        self.min_thresh = min_thresh  # never go below this (Lab units)
        self.l_weight = l_weight      # brightness counts less than colour (soft shadows)
        self.profile = None           # (H, 3) belt colour per row, Lab
        self.prev_fg = None
        self.k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        # opening sized from the smallest real object: removes seams, specks and dust
        # (anything thinner than ~60 % of the smallest object) before blobs are joined
        open_px = max(3, int(open_px) | 1)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def apply(self, strip_bgr):
        lab = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.mode == "colour":
            diff = np.sqrt((lab[..., 1] - 128.0) ** 2 + (lab[..., 2] - 128.0) ** 2)
            mask = (diff > self.chroma_min).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            solid = np.zeros_like(mask)
            cv2.drawContours(solid, cnts, -1, 255, thickness=cv2.FILLED)
            self.prev_fg = solid
            return solid, diff
        if self.profile is not None and self.prev_fg is not None:
            occupied = cv2.dilate(self.prev_fg, self.k_dil) > 0
            filled = np.where(occupied[..., None], self.profile[:, None, :], lab)
            row = np.median(filled, axis=1)
        else:
            row = np.median(lab, axis=1)
        # belt colour changes slowly across the width: smooth the profile over rows
        row = cv2.GaussianBlur(row.reshape(-1, 1, 3), (1, 7), 0).reshape(-1, 3)
        self.profile = row if self.profile is None else 0.4 * self.profile + 0.6 * row

        d = lab - self.profile[:, None, :]
        diff = np.sqrt(self.l_weight * d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
        noise = float(np.median(diff))  # most pixels are belt, so this is belt noise
        thr = max(self.min_thresh, self.k * noise)

        mask = (diff > thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        # fill holes (labels, shiny tops) so each object is one solid blob
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros_like(mask)
        cv2.drawContours(solid, cnts, -1, 255, thickness=cv2.FILLED)
        self.prev_fg = solid
        return solid, diff


# --------------------------------------------------------------------------------------
# Splitting objects that touch
# --------------------------------------------------------------------------------------
def split_touching(blob, min_peak_px, neck_ratio=0.72):
    """Splits one blob into separate objects where there is a 'neck'.

    Two touching objects give a distance transform with two hills and a low saddle
    where they touch. One long object (a pen, a bottle lying down) gives one long ridge
    with no saddle. So: find the hills, join two hills when the ridge between them
    never drops below neck_ratio of the lower hill, then cut between the groups.

    Returns a list of uint8 masks, each the same size as blob.
    """
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    if dmax < 2 * min_peak_px:
        return [blob]
    win = max(3, int(dmax * 0.8) | 1)
    dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
    peak_mask = ((dist >= dil - 1e-3) & (dist > max(min_peak_px, 0.4 * dmax))).astype(np.uint8)
    n, lbl, _, cents = cv2.connectedComponentsWithStats(peak_mask, connectivity=8)
    if n <= 2:  # background + one peak
        return [blob]
    peaks = []
    for i in range(1, n):
        cx, cy = cents[i]
        peaks.append((float(cx), float(cy), float(dist[lbl == i].max())))

    parent = list(range(len(peaks)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    h, w = dist.shape
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            x1, y1, v1 = peaks[i]
            x2, y2, v2 = peaks[j]
            steps = int(max(abs(x2 - x1), abs(y2 - y1))) + 2
            xs = np.clip(np.linspace(x1, x2, steps).round().astype(int), 0, w - 1)
            ys = np.clip(np.linspace(y1, y2, steps).round().astype(int), 0, h - 1)
            neck = float(dist[ys, xs].min())
            if neck >= neck_ratio * min(v1, v2):
                parent[find(i)] = find(j)

    groups = {}
    for i in range(len(peaks)):
        groups.setdefault(find(i), []).append(i + 1)
    if len(groups) < 2:
        return [blob]

    # assign every blob pixel to the group whose edge is closest: distance to a peak
    # minus that peak's radius (an additively weighted Voronoi split). For two touching
    # round things the cut falls exactly on the contact point; cheaper than a watershed.
    ys, xs = np.nonzero(blob)
    score = np.full((len(groups), len(xs)), np.inf, np.float32)
    for gi, members in enumerate(groups.values()):
        for m in members:
            px, py, pv = peaks[m - 1]
            score[gi] = np.minimum(score[gi], np.hypot(xs - px, ys - py) - pv)
    owner = np.argmin(score, axis=0)
    parts = []
    for gi in range(len(groups)):
        part = np.zeros_like(blob)
        part[ys[owner == gi], xs[owner == gi]] = 255
        part = cv2.morphologyEx(part, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if cv2.countNonZero(part) > 0:
            parts.append(part)
    return parts if parts else [blob]


class Detection:
    __slots__ = ("cx", "cy", "area", "box", "cnt")

    def __init__(self, cnt):
        m = cv2.moments(cnt)
        self.area = float(m["m00"])
        self.cx = m["m10"] / m["m00"]
        self.cy = m["m01"] / m["m00"]
        self.box = cv2.boundingRect(cnt)
        self.cnt = cnt


def detect_objects(mask, min_area_px, min_peak_px, min_thick_px):
    dets = []
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_px:
            continue
        pad = 2
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        blob = (lbl[y0:y1, x0:x1] == i).astype(np.uint8) * 255
        for part in split_touching(blob, min_peak_px):
            cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) < 0.5 * min_area_px:
                continue
            # belt splices, seams and scratches are thin lines that move with the belt;
            # a real object is at least min_size thick in both directions
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            if min(rw, rh) < min_thick_px:
                continue
            dets.append(Detection(c + np.array([x0, y0])))
    return dets


class WatershedSplitter:
    """Marker watershed for objects packed edge to edge (fruit in cups, parcels in a queue).

    When the belt is never visible between objects, the object mask is one long band and
    its distance transform has no hill per object, so split_touching sees nothing to cut.
    What still separates two touching round objects is shading: each one is lit from
    above, and where it curves away (its rim, the crease where it meets the next one) it
    is darker than its own middle. So:

      1. brightness = max(B, G, R), which barely depends on the skin colour (a red and a
         yellow apple are both bright), only on the light falling on it;
      2. the local mean brightness of the object pixels around each pixel (normalised
         blur, so the dark belt does not pull the rim down);
      3. 'core' = object pixels not darker than that local mean by more than a margin:
         the rims and creases drop out and every object keeps a body of its own;
      4. markers = maxima of the distance transform of the core, at least min_sep apart
         (tied to the object size), so a letter of a watermark or a stem cavity that cuts
         a hole in one body does not give it two markers;
      5. cv2.watershed on the smoothed image grows the markers out to the edges, where the
         colour changes fastest; the background is a marker of its own;
      6. every region is one object.
    """

    def __init__(self, size_px, shade_sigma=0.25, shade_drop=4.0, min_sep=0.6, min_core=0.1, neck=0.0,
                 seed_sep=0.6, snap=0.4, static_frames=0):
        self.size = float(size_px)
        self.static_frames = float(static_frames)
        self.static = None
        self.n_learn = 0
        self.neck = float(neck)
        self.seed_sep = seed_sep * self.size
        self.snap = snap * self.size
        self.sigma = max(1.0, shade_sigma * self.size)
        self.drop = float(shade_drop)
        self.min_core = min_core * self.size
        sep = max(3, int(round(min_sep * self.size)) | 1)
        self.k_sep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sep, sep))
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def markers(self, strip_bgr, solid, learn=True):
        v = cv2.GaussianBlur(strip_bgr.max(axis=2).astype(np.float32), (0, 0), 1.0)
        objf = (solid > 0).astype(np.float32)
        local = cv2.GaussianBlur(v * objf, (0, 0), self.sigma) / np.maximum(
            cv2.GaussianBlur(objf, (0, 0), self.sigma), 1e-3)
        shade = v - local
        if self.static_frames > 0:
            # a fixed camera can have something burnt into the picture (a watermark, a
            # timestamp, a logo, a scratch on the lens): it stays put while the belt and the
            # objects move, so its mark on the shading is the part that does not change.
            # Its running average is learned while the belt runs and taken away.
            if learn or self.static is None:
                a = min(1.0, max(1.0 / (self.n_learn + 1), 1.0 / self.static_frames))
                self.static = shade.copy() if self.static is None else (1 - a) * self.static + a * shade
                self.n_learn += 1
            shade = shade - min(1.0, self.n_learn / self.static_frames) * self.static
        core = ((shade > -self.drop) & (solid > 0)).astype(np.uint8) * 255
        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, self.k3)
        dist = cv2.distanceTransform(core, cv2.DIST_L2, 5)
        peaks = ((dist >= cv2.dilate(dist, self.k_sep) - 1e-3) & (dist >= self.min_core)).astype(np.uint8)
        n, lbl, _, cents = cv2.connectedComponentsWithStats(peaks, connectivity=8)
        if n > 2 and self.neck > 0:
            # two peaks joined by a thick stretch of core (no crease between them) are one
            # object with a hole in its body (stem cavity, glare, overlay text): one marker
            pk = [(float(cents[i][0]), float(cents[i][1]), float(dist[lbl == i].max())) for i in range(1, n)]
            parent = list(range(len(pk)))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a
            h, w = dist.shape
            for i in range(len(pk)):
                for j in range(i + 1, len(pk)):
                    (x1, y1, v1), (x2, y2, v2) = pk[i], pk[j]
                    if np.hypot(x2 - x1, y2 - y1) > 1.5 * self.size:
                        continue
                    steps = int(max(abs(x2 - x1), abs(y2 - y1))) + 2
                    xs = np.clip(np.linspace(x1, x2, steps).round().astype(int), 0, w - 1)
                    ys = np.clip(np.linspace(y1, y2, steps).round().astype(int), 0, h - 1)
                    if float(dist[ys, xs].min()) >= self.neck * min(v1, v2):
                        parent[find(i)] = find(j)
            remap = np.zeros(n, np.int32)
            roots = {}
            for i in range(len(pk)):
                remap[i + 1] = roots.setdefault(find(i), len(roots) + 1)
            lbl = remap[lbl]
            n = len(roots) + 1
        return n, lbl, dist

    def split(self, strip_bgr, solid, seeds=None, learn=True):
        """Label image: 0 = background, 1 = belt, 2.. = one object each.

        seeds: predicted positions of the objects already tracked, oldest first. Each one
        takes the marker found next to it (or keeps a marker of its own where it is
        predicted to be), and a new marker is only accepted at least seed_sep away from
        all of them. So an object keeps one marker from frame to frame, and a second
        bright spot on an object that is already tracked does not start a second object.
        """
        n, lbl, _ = self.markers(strip_bgr, solid, learn)
        markers = np.zeros(solid.shape, np.int32)
        markers[cv2.dilate(solid, self.k_bg) == 0] = 1
        nxt = 2
        if seeds is None:
            for i in range(1, n):
                markers[lbl == i] = nxt
                nxt += 1
        else:
            h, w = solid.shape
            cents = {}
            for i in range(1, n):
                yy, xx = np.nonzero(lbl == i)
                cents[i] = (float(xx.mean()), float(yy.mean()))
            placed = []
            for sx, sy in seeds:
                ix, iy = int(round(sx)), int(round(sy))
                if not (0 <= ix < w and 0 <= iy < h) or solid[iy, ix] == 0:
                    continue
                if any(np.hypot(sx - px, sy - py) < self.seed_sep for px, py in placed):
                    continue   # two tracks on one object: the older one keeps it
                best, bi = self.snap, None
                for i, (cx, cy) in cents.items():
                    d = np.hypot(cx - sx, cy - sy)
                    if d < best:
                        best, bi = d, i
                if bi is not None:
                    markers[lbl == bi] = nxt
                    placed.append(cents.pop(bi))
                else:
                    cv2.circle(markers, (ix, iy), 2, nxt, -1)
                    placed.append((sx, sy))
                nxt += 1
            for i, (cx, cy) in cents.items():
                if all(np.hypot(cx - px, cy - py) >= self.seed_sep for px, py in placed):
                    markers[lbl == i] = nxt
                    placed.append((cx, cy))
                    nxt += 1
        # a blob with no marker (too thin for the core test) is still one object
        nb, blbl, _, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
        for i in range(1, nb):
            comp = blbl == i
            if not (markers[comp] > 1).any():
                d = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
                y, x = np.unravel_index(int(np.argmax(d)), d.shape)
                markers[y, x] = nxt
                nxt += 1
        img = cv2.GaussianBlur(strip_bgr, (0, 0), 1.5)
        ws = cv2.watershed(img, markers)
        ws[(ws < 2) | (solid == 0)] = 0
        return ws, nxt


def detect_objects_ws(strip_bgr, mask, splitter, min_area_px, min_thick_px, seeds=None, learn=True):
    ws, nxt = splitter.split(strip_bgr, mask, seeds, learn)
    dets = []
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for lab in range(2, nxt):
        part = (ws == lab).astype(np.uint8) * 255
        if cv2.countNonZero(part) < 0.5 * min_area_px:
            continue
        part = cv2.morphologyEx(part, cv2.MORPH_OPEN, k3)
        cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 0.5 * min_area_px:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) < min_thick_px:
            continue
        dets.append(Detection(c))
    return dets


# --------------------------------------------------------------------------------------
# Tracking + counting
# --------------------------------------------------------------------------------------
class Track:
    def __init__(self, tid, det, t):
        self.id = tid
        self.cx, self.cy = det.cx, det.cy
        self.area = det.area
        self.box = det.box
        self.cnt = det.cnt
        self.hist = deque(maxlen=90)
        if det.box[0] > 1:
            self.hist.append((t, det.cx, det.cy))
        self.t_last = t
        self.t_first = t
        self.hits = 1
        self.missed = 0
        self.vx = None          # px/s along the belt (least squares over a short window)
        self.speed_disp = None  # smoothed cm/s for display
        self.side = None
        self.counted = False
        self.count_index = None
        self.speeds = array("d")   # cm/s for every measured frame (plain doubles, no tuples)

    def record(self):
        """The compact row written to objects.csv. Once a track has left, only this is kept
        (contour, history and the speed list are dropped), so memory stays flat on an
        always-on camera."""
        sp = self.speeds
        return (self.id, round(self.t_first, 2), round(self.t_last, 2), self.count_index is not None,
                self.count_index or "",
                round(float(np.median(sp)), 2) if sp else "",
                round(float(np.min(sp)), 2) if sp else "",
                round(float(np.max(sp)), 2) if sp else "")

    def predict(self, t, fallback_vx):
        vx = self.vx if self.vx is not None else (fallback_vx or 0.0)
        return self.cx + vx * (t - self.t_last), self.cy

    def update(self, det, t, window_s, fully_inside=True):
        self.cx, self.cy = det.cx, det.cy
        self.area = 0.7 * self.area + 0.3 * det.area
        self.box, self.cnt = det.box, det.cnt
        if not fully_inside:
            # half in view: the centroid moves slower/faster than the object while it
            # enters/leaves, so do not use it for speed
            self.t_last, self.hits, self.missed = t, self.hits + 1, 0
            return
        self.hist.append((t, det.cx, det.cy))
        self.t_last = t
        self.hits += 1
        self.missed = 0
        pts = [(tt, xx) for tt, xx, _ in self.hist if t - tt <= window_s]
        if len(pts) >= 3 and pts[-1][0] - pts[0][0] > 1e-3:
            ts = np.array([p[0] for p in pts])
            xs = np.array([p[1] for p in pts])
            ts = ts - ts.mean()
            self.vx = float((ts * (xs - xs.mean())).sum() / (ts * ts).sum())

    def coast(self, t, fallback_vx):
        # not seen this frame (merged with a neighbour, hidden, glare): move it with
        # its own velocity so it is matched again when it reappears
        self.cx, self.cy = self.predict(t, fallback_vx)
        self.t_last = t
        self.missed += 1


class Tracker:
    def __init__(self, ppcm, count_x, hyst_px, gate_cm=4.0, max_missed=12, min_hits=3,
                 window_s=0.6):
        self.ppcm = ppcm
        self.count_x = count_x
        self.hyst = hyst_px
        self.gate_px = gate_cm * ppcm
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.window_s = window_s
        self.tracks = []
        self.next_id = 1
        self.count = 0
        self.events = []      # (t, track_id, speed_cm_s)
        self.event_cy = []    # strip y (across the belt) of each counted object, same order
        self.gap_len_px = 0.0  # > 0: see same_object_crossed (set from the config)
        self.gap_dy_px = 0.0
        self.finished = []    # Track.record() rows of tracks that left, for the per-object log

    def reset_count(self):
        """'r' key: count from zero again. The count events and the per-object rows restart
        too, so count_events.csv, objects.csv and summary.json agree with what is shown.
        Objects already past the line keep their internal 'counted' flag, so they are not
        counted a second time."""
        self.count = 0
        self.events.clear()
        self.event_cy.clear()
        self.finished.clear()
        for tr in self.tracks:
            tr.count_index = None

    def step(self, dets, t, belt_vx, strip_w):
        preds = [tr.predict(t, belt_vx) for tr in self.tracks]
        pairs = []
        for ti, (px, py) in enumerate(preds):
            tr = self.tracks[ti]
            gate = max(self.gate_px, 0.6 * np.sqrt(tr.area))
            for di, d in enumerate(dets):
                dist = np.hypot(d.cx - px, d.cy - py)
                if dist < gate:
                    pairs.append((dist, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for dist, ti, di in pairs:  # greedy nearest-first assignment
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            x, _, w, _ = dets[di].box
            inside = x > 1 and x + w < strip_w - 2
            self.tracks[ti].update(dets[di], t, self.window_s, inside)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.coast(t, belt_vx)
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(self.next_id, d, t))
                self.next_id += 1

        alive = []
        for tr in self.tracks:
            if tr.vx is not None and tr.missed == 0:
                s = tr.vx / self.ppcm
                tr.speeds.append(s)
                tr.speed_disp = s if tr.speed_disp is None else 0.6 * tr.speed_disp + 0.4 * s
            self._check_line(tr, t)
            gone = tr.missed > self.max_missed or tr.cx > strip_w + 4 * self.ppcm or tr.cx < -8 * self.ppcm
            if gone:
                if tr.hits >= self.min_hits:
                    self.finished.append(tr.record())
            else:
                alive.append(tr)
        self.tracks = alive

    def same_object_crossed(self, tr, t):
        """Only when gap_len_px is set (packed objects): True if another count happened at
        the same place across the belt less than gap_len_px / speed seconds ago. Two objects
        in one lane cannot pass the line closer together than their length allows, so a
        second crossing that soon is a second track on the same object (a split region)."""
        if not self.gap_len_px:
            return False
        v = abs(tr.vx) if tr.vx else 0.0
        if v <= 0:
            return False
        gap = self.gap_len_px / v
        for (te, _, _), cy in zip(reversed(self.events), reversed(self.event_cy)):
            if t - te > gap:
                break
            if abs(cy - tr.cy) < self.gap_dy_px:
                return True
        return False

    def _check_line(self, tr, t):
        if tr.cx < self.count_x - self.hyst:
            side = -1
        elif tr.cx > self.count_x + self.hyst:
            side = 1
        else:
            side = tr.side
        if tr.side == -1 and side == 1 and not tr.counted and tr.hits >= self.min_hits:
            tr.counted = True
            if self.same_object_crossed(tr, t):
                tr.side = side
                return
            self.count += 1
            tr.count_index = self.count
            sp = tr.speed_disp if tr.speed_disp is not None else float("nan")
            self.events.append((t, tr.id, sp))
            self.event_cy.append(tr.cy)
        tr.side = side


# --------------------------------------------------------------------------------------
# Belt speed
# --------------------------------------------------------------------------------------
class BeltSpeed:
    """Speed of the belt surface itself.

    Main source: optical flow on the belt texture (seams, scratches, dirt) with the
    objects masked out, since an object can slip or be held by a guide while the belt
    keeps moving. Corners are tracked forward and backward and only consistent ones are
    kept; the median shift along x is the belt shift. If the belt has no usable texture
    (a clean, even belt), it falls back to the median speed of the objects riding on it.
    """

    def __init__(self, ppcm, stop_cm_s=0.6, min_points=12, min_corner=1.5e-4):
        self.ppcm = ppcm
        # a corner must be at least this strong (min eigenvalue) to count as real belt
        # texture; sensor noise and JPEG block edges are weaker and do not move with the
        # belt, so tracking them would make a running plain belt look stopped
        self.min_corner = min_corner
        self.stop = stop_cm_s
        self.min_points = min_points
        self.prev_gray = None
        self.prev_belt = None
        self.prev_t = None
        self.samples = deque()           # (t, cm/s)
        self.history = deque()           # (t, cm/s) for the "normal speed" reference
        self.value = None
        self.source = "-"
        self.last_valid_t = None
        self.k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    def _texture(self, gray, dt):
        mask = cv2.erode(self.prev_belt, self.k_erode)
        pts = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=200, qualityLevel=0.01,
                                      minDistance=5, mask=mask, blockSize=5)
        if pts is not None:
            eig = cv2.cornerMinEigenVal(self.prev_gray, 5, 3)
            xy = pts.reshape(-1, 2).astype(int)
            pts = pts[eig[xy[:, 1], xy[:, 0]] >= self.min_corner]
        if pts is None or len(pts) < self.min_points:
            return None
        lk = dict(winSize=(17, 17), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, nxt, None, **lk)
        fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7)
        d = (nxt - pts).reshape(-1, 2)[good]
        if len(d) < self.min_points:
            return None
        dx = d[:, 0]
        med = float(np.median(dx))
        mad = float(np.median(np.abs(dx - med)))
        agree = np.abs(dx - med) < max(0.6, 3 * mad)
        if agree.mean() < 0.6 or abs(float(np.median(d[:, 1]))) > 1.5:
            return None
        return med / dt / self.ppcm

    def update(self, strip_bgr, fg_mask, tracks, t):
        gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
        belt = cv2.bitwise_not(cv2.dilate(fg_mask, self.k_erode))
        inst, src = None, None
        if self.prev_gray is not None and t > self.prev_t:
            inst = self._texture(gray, t - self.prev_t)
            if inst is not None:
                src = "belt texture"
        moving = [tr.vx / self.ppcm for tr in tracks
                  if tr.vx is not None and tr.missed == 0 and tr.hits >= 4]
        obj_v = float(np.median(moving)) if moving else None
        if inst is None and obj_v is not None:
            inst, src = obj_v, "objects"
        elif (inst is not None and abs(inst) < self.stop and len(moving) >= 2
              and min(moving) > 3 * self.stop and max(moving) < 1.5 * min(moving)):
            # texture says stopped but every object is moving the same way: the corners
            # were stuck to the camera (glare, compression blocks), not to the belt
            inst, src = obj_v, "objects (texture static)"
        self.prev_gray, self.prev_belt, self.prev_t = gray, belt, t

        if inst is not None:
            self.samples.append((t, inst))
            self.last_valid_t = t
            self.source = src
        while self.samples and t - self.samples[0][0] > 0.4:
            self.samples.popleft()
        if self.samples:
            self.value = float(np.median([v for _, v in self.samples]))
            self.history.append((t, self.value))
        elif self.last_valid_t is None or t - self.last_valid_t > 1.5:
            self.value = None
            self.source = "no texture / no objects"
        while self.history and t - self.history[0][0] > 30:
            self.history.popleft()
        return self.value

    def state(self):
        if self.value is None:
            return "UNKNOWN"
        if abs(self.value) < self.stop:
            return "STOPPED"
        if self.value < 0:
            return "REVERSE"
        moving = [v for _, v in self.history if v > self.stop]
        if len(moving) > 10:
            normal = float(np.percentile(moving, 90))
            if self.value < 0.7 * normal:
                return "SLOWING"
        return "RUNNING"


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------
STATE_COLOURS = {"RUNNING": (80, 200, 80), "SLOWING": (0, 190, 255), "STOPPED": (60, 60, 240),
                 "REVERSE": (200, 80, 200), "UNKNOWN": (170, 170, 170)}


def fmt_speed(v):
    """A speed as text: '12.3 cm/s', or '--' when it is not known. Anything under 0.05 cm/s
    either way reads 0.0, so a stopped belt never shows -0.0."""
    if v is None or v != v:   # v != v is True only for NaN
        return "--"
    return f"{v if abs(v) >= 0.05 else 0.0:.1f} cm/s"


def label_box(text, org, scale, thick=1):
    """The rectangle (x0, y0, x1, y1), corners included, that put_label fills for text at org."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    return x - 2, y - th - 4, x + tw + 2, y + base


def put_label(img, text, org, scale=0.55, colour=(255, 255, 255), bg=(0, 0, 0), thick=1):
    x0, y0, x1, y1 = label_box(text, org, scale, thick)
    cv2.rectangle(img, (x0, y0), (x1, y1), bg, -1)
    cv2.putText(img, text, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick,
                cv2.LINE_AA)


def overlap(a, b, gap=2):
    """Pixels shared by rectangles a and b (x0, y0, x1, y1), with b grown by gap on each side."""
    w = min(a[2], b[2] + gap) - max(a[0], b[0] - gap) + 1
    h = min(a[3], b[3] + gap) - max(a[1], b[1] - gap) + 1
    return max(0, w) * max(0, h)


def place_tag(text, poly, taken, frame_w, frame_h, scale=0.5):
    """Text origin for an object's tag, inside the frame and clear of every rectangle in
    taken (the tags placed before it, other labels, the panel).

    Tries just above the box, then just below it, then inside it; if all three are taken it
    steps further up and down, and if nothing is free it takes the spot with the least
    overlap. The rectangle used is added to taken.
    """
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    top = poly[np.argmin(poly[:, 1])]
    bottom = poly[np.argmax(poly[:, 1])]
    cx, cy = poly.mean(axis=0)
    above = (top[0] - 10, top[1] - 6)
    below = (above[0], bottom[1] + th + 6)   # same x as above, so it starts under its own box
    spots = [above, below, (cx - tw / 2.0, cy + th / 2.0)]
    step = th + base + 6
    for k in range(1, 4):
        spots += [(above[0], above[1] - k * step), (below[0], below[1] + k * step)]
    best = None
    for x, y in spots:
        org = (min(max(int(x), 2), frame_w - tw - 3), min(max(int(y), th + 4), frame_h - base - 1))
        box = label_box(text, org, scale)
        cover = sum(overlap(box, b) for b in taken)
        if best is None or cover < best[0]:
            best = (cover, org, box)
        if cover == 0:
            break
    taken.append(best[2])
    return best[1]


def draw(frame, view, tracker, belt, fg_mask, strip, fps_proc, show_inset=True):
    out = frame.copy()
    H, W = out.shape[:2]
    cv2.polylines(out, [view.quad.astype(np.int32)], True, (255, 200, 0), 2, cv2.LINE_AA)
    line = view.to_image([[tracker.count_x, 0], [tracker.count_x, view.H - 1]]).astype(np.int32)
    cv2.line(out, tuple(line[0]), tuple(line[1]), (0, 0, 255), 2, cv2.LINE_AA)
    line_org = line[1] + np.array([6, 18])
    put_label(out, "count line", line_org, 0.45, (255, 255, 255), (0, 0, 160))

    st = belt.state()
    bvv = None if belt.value is None else (belt.value if abs(belt.value) >= 0.05 else 0.0)
    bv = "--" if bvv is None else f"{bvv:.1f} cm/s  ({bvv * 0.6:.2f} m/min)"
    panel = [("PASSED", f"{tracker.count}", (255, 255, 255)),
             ("BELT", bv, (255, 255, 255)),
             ("STATE", st, STATE_COLOURS[st]),
             ("ON BELT", f"{sum(1 for t in tracker.tracks if t.hits >= tracker.min_hits)}", (255, 255, 255))]
    x0, y0 = 12, 12
    panel_box = (x0 - 6, y0 - 6, x0 + 360, y0 + 26 * len(panel) + 26)

    inset = None
    if show_inset:
        inset = strip.copy()
        tint = np.zeros_like(inset)
        tint[fg_mask > 0] = (0, 200, 255)
        inset = cv2.addWeighted(inset, 1.0, tint, 0.45, 0)
        cv2.line(inset, (int(tracker.count_x), 0), (int(tracker.count_x), view.H - 1), (0, 0, 255), 1)
        for tr in tracker.tracks:
            if tr.hits >= tracker.min_hits:
                cv2.circle(inset, (int(tr.cx), int(tr.cy)), 3, (0, 255, 0), -1)
        max_w = int(W * 0.42)
        s = min(1.0, max_w / inset.shape[1])
        inset = cv2.resize(inset, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ih, iw = inset.shape[:2]
        if not (ih + 30 < H and iw + 20 < W):
            inset = None
        inset_title = "top-down belt view (what the counter sees)"
        title_org = (W - iw - 8, H - ih - 16)

    # all boxes first and the tags on top, so no box line runs through a tag
    tags = []
    for tr in tracker.tracks:
        if tr.hits < tracker.min_hits:
            continue
        x, y, w, h = tr.box
        dx = tr.cx - (x + w / 2.0)  # follow the predicted centre while coasting
        poly = view.to_image([[x + dx, y], [x + w + dx, y], [x + w + dx, y + h], [x + dx, y + h]])
        col = (0, 220, 0) if tr.counted else (0, 220, 255)
        if tr.missed:
            col = (150, 150, 150)
        cv2.polylines(out, [poly.astype(np.int32)], True, col, 2, cv2.LINE_AA)
        tags.append((f"#{tr.id} {fmt_speed(tr.speed_disp)}", poly, col))
    # a tag never covers an earlier tag, the count line label, the panel or the inset
    taken = [label_box("count line", line_org, 0.45), panel_box]
    if inset is not None:
        taken.append((W - iw - 11, label_box(inset_title, title_org, 0.42)[1], W - 9, H - 9))
    for text, poly, col in tags:
        put_label(out, text, place_tag(text, poly, taken, W, H), 0.5, (0, 0, 0), col)

    cv2.rectangle(out, panel_box[:2], panel_box[2:], (20, 20, 20), -1)
    for i, (k, v, c) in enumerate(panel):
        y = y0 + 20 + 26 * i
        cv2.putText(out, k, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(out, v, (x0 + 95, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, c, 2, cv2.LINE_AA)
    cv2.putText(out, f"belt speed from: {belt.source}   proc {fps_proc:.0f} fps",
                (x0, y0 + 26 * len(panel) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1,
                cv2.LINE_AA)

    if inset is not None:
        out[H - ih - 10:H - 10, W - iw - 10:W - 10] = inset
        cv2.rectangle(out, (W - iw - 11, H - ih - 11), (W - 9, H - 9), (255, 200, 0), 1)
        put_label(out, inset_title, title_org, 0.42, (255, 255, 255), (40, 40, 40))
    return out


# --------------------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------------------
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    defaults = {"px_per_cm": 5.0, "count_line": 0.6, "min_object_area_cm2": 6.0,
                "min_object_size_cm": 2.0, "stop_speed_cm_s": 0.6, "fg_k": 3.5,
                "fg_min_thresh": 9.0, "track_gate_cm": 4.0, "coast_seconds": 0.5}
    for k, v in defaults.items():
        cfg.setdefault(k, v)
    return cfg


def open_source(src):
    if src.isdigit():
        return cv2.VideoCapture(int(src)), True
    live = src.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    return cv2.VideoCapture(src), live


def file_time(cap, frame_idx, fps, prev_t):
    """Time in seconds of the frame just read from a video FILE.

    Phone videos are often variable frame rate, so frame_idx / fps drifts away from the
    real time and every speed is off. The container timestamp is right: with the FFMPEG
    backend, CAP_PROP_POS_MSEC after read() is the timestamp of the frame just read (0 for
    the first frame). If it is missing, 0 or does not move forward, fall back to
    frame_idx / fps (and never go back in time).
    """
    t_idx = frame_idx / fps
    ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    t = ms / 1000.0 if (ms == ms and ms > 0) else None   # ms == ms is False for NaN
    if t is None or (prev_t is not None and t <= prev_t):
        t = t_idx
        if prev_t is not None and t <= prev_t:
            t = prev_t + 1.0 / fps
    elif abs(t - t_idx) < 5e-4:
        # constant frame rate: the same time, but keep the exact frame_idx / fps value so
        # the 0.4 s / 0.6 s windows fall on the same frames as before (no float noise)
        t = t_idx
    return t


def write_logs(log_dir, tracker, belt_rows, summary):
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "count_events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "track_id", "count", "speed_cm_s"])
        for i, (t, tid, sp) in enumerate(tracker.events, 1):
            w.writerow([round(t, 2), tid, i, round(sp, 2) if sp == sp else ""])
    objects = tracker.finished + [tr.record() for tr in tracker.tracks if tr.hits >= tracker.min_hits]
    with open(os.path.join(log_dir, "objects.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "first_seen_s", "last_seen_s", "counted", "count_index",
                    "median_speed_cm_s", "min_speed_cm_s", "max_speed_cm_s"])
        w.writerows(sorted(objects, key=lambda r: r[0]))
    with open(os.path.join(log_dir, "belt_speed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "belt_speed_cm_s", "state", "source", "count"])
        w.writerows(belt_rows)
    with open(os.path.join(log_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Real-time conveyor counter (objects, object speed, belt speed)")
    ap.add_argument("--source", required=True, help="video file, camera index (0) or rtsp:// URL")
    ap.add_argument("--config", required=True, help="belt_config.json from calibrate.py")
    ap.add_argument("--out", help="write the annotated video here (mp4)")
    ap.add_argument("--log-dir", help="write CSV/JSON logs here")
    ap.add_argument("--no-display", action="store_true", help="headless (no window)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--display-width", type=int, default=1280)
    ap.add_argument("--min-object-cm", type=float,
                    help="smallest object thickness in cm; replaces min_object_size_cm from the config. "
                         "For pens, coins, batteries try --min-object-cm 1 --min-area-cm2 1.5; lower limits "
                         "also count printed marks, splices and seams on the belt as objects")
    ap.add_argument("--min-area-cm2", type=float,
                    help="smallest object area in cm^2; replaces min_object_area_cm2 from the config "
                         "(see --min-object-cm)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.min_object_cm is not None:
        if args.min_object_cm <= 0:
            raise SystemExit("--min-object-cm must be > 0")
        cfg["min_object_size_cm"] = args.min_object_cm
    if args.min_area_cm2 is not None:
        if args.min_area_cm2 <= 0:
            raise SystemExit("--min-area-cm2 must be > 0")
        cfg["min_object_area_cm2"] = args.min_area_cm2
    cap, live = open_source(args.source)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:
        fps = 25.0

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("no frames")
    fh, fw = frame.shape[:2]
    quad = np.float32(cfg["belt_quad"])
    cw, ch = cfg.get("frame_size", [fw, fh])
    quad *= np.float32([fw / cw, fh / ch])  # calibration may have been on another resolution

    ppcm = float(cfg["px_per_cm"])
    view = BeltView(quad, cfg["belt_length_cm"], cfg["belt_width_cm"], ppcm)
    fg = BeltForeground(k=cfg["fg_k"], min_thresh=cfg["fg_min_thresh"],
                        open_px=0.6 * cfg["min_object_size_cm"] * ppcm,
                        mode=cfg.get("fg_mode", "rows"), chroma_min=cfg.get("fg_chroma_min", 20.0))
    min_area = cfg["min_object_area_cm2"] * ppcm * ppcm
    min_peak = 0.5 * cfg["min_object_size_cm"] * ppcm
    min_thick = cfg["min_object_size_cm"] * ppcm
    tracker = Tracker(ppcm, count_x=cfg["count_line"] * view.W, hyst_px=1.0 * ppcm,
                      gate_cm=cfg["track_gate_cm"],
                      max_missed=max(3, int(round(cfg["coast_seconds"] * fps))))
    belt = BeltSpeed(ppcm, stop_cm_s=cfg["stop_speed_cm_s"])
    splitter = None
    if cfg.get("fg_mode", "rows") == "colour" and cfg.get("split_mode", "neck") == "watershed":
        splitter = WatershedSplitter(cfg.get("object_size_cm", 8.0) * ppcm,
                                     shade_sigma=cfg.get("ws_shade_sigma", 0.25),
                                     shade_drop=cfg.get("ws_shade_drop", 4.0),
                                     min_sep=cfg.get("ws_min_sep", 0.6),
                                     min_core=cfg.get("ws_min_core", 0.1),
                                     neck=cfg.get("ws_neck", 0.0),
                                     seed_sep=cfg.get("ws_seed_sep", 0.6),
                                     snap=cfg.get("ws_snap", 0.4),
                                     static_frames=cfg.get("ws_static_s", 0.0) * fps)
    track_seeds = splitter is not None and bool(cfg.get("ws_track_seeds", False))
    if splitter is not None and cfg.get("count_gap", 0.0) > 0:
        tracker.gap_len_px = cfg["count_gap"] * splitter.size
        tracker.gap_dy_px = 0.5 * splitter.size

    writer = None
    disp_scale = min(1.0, args.display_width / fw)
    if args.out:
        bad_out = (f"could not open {args.out} to write the annotated video "
                   "(give a .mp4 file name in a folder you can write to)")
        if os.path.isdir(args.out):   # OpenCV 'opens' a folder, then hangs when closing it
            cap.release()
            raise SystemExit(bad_out)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        size = (int(fw * disp_scale), int(fh * disp_scale))
        try:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        except cv2.error:   # e.g. a file extension OpenCV does not know
            writer = None
        if writer is None or not writer.isOpened():
            cap.release()
            raise SystemExit(bad_out)

    belt_rows = []
    frame_idx = 0
    prev_t = None
    t0 = time.monotonic()
    proc_times = deque(maxlen=50)
    total_proc = 0.0
    paused = False
    shown = False
    next_log_t = 0.0

    # try/finally: on Ctrl+C, a camera error or any exception the video is still closed
    # properly and the logs of everything measured so far are still written
    try:
        while ok:
            t = (time.monotonic() - t0) if live else file_time(cap, frame_idx, fps, prev_t)
            tic = time.perf_counter()

            strip = view.warp(frame)
            mask, _ = fg.apply(strip)
            if splitter is None:
                dets = detect_objects(mask, min_area, min_peak, min_thick)
            else:
                seeds = None
                if track_seeds:
                    bvx = None if belt.value is None else belt.value * ppcm
                    seeds = [tr.predict(t, bvx) for tr in tracker.tracks]
                # learn the static overlay only while the belt runs (a stopped object must not
                # become part of the picture)
                learn = belt.value is None or abs(belt.value) >= belt.stop
                dets = detect_objects_ws(strip, mask, splitter, min_area, min_thick, seeds, learn)
            belt_vx_px = None if belt.value is None else belt.value * ppcm
            n_events = len(tracker.events)
            tracker.step(dets, t, belt_vx_px, view.W)
            belt.update(strip, mask, tracker.tracks, t)

            dt_proc = time.perf_counter() - tic
            total_proc += dt_proc
            proc_times.append(dt_proc)
            fps_proc = 1.0 / max(1e-6, float(np.mean(proc_times)))

            # one line per count, so a headless camera / RTSP run shows live numbers
            for i, (te, tid, sp) in enumerate(tracker.events[n_events:], n_events + 1):
                print(f"count {i}  t={te:.1f}s  id {tid}  object {fmt_speed(sp)}  belt {fmt_speed(belt.value)}",
                      flush=True)

            if args.log_dir and t >= next_log_t:
                belt_rows.append((round(t, 2), None if belt.value is None else round(belt.value, 2),
                                  belt.state(), belt.source, tracker.count))
                next_log_t = t + 0.5

            if writer is not None or not args.no_display:
                vis = draw(frame, view, tracker, belt, mask, strip, fps_proc)
                if disp_scale != 1.0:
                    vis = cv2.resize(vis, None, fx=disp_scale, fy=disp_scale, interpolation=cv2.INTER_AREA)
                if writer is not None:
                    writer.write(vis)
                if not args.no_display:
                    try:
                        cv2.imshow("conveyor counter  (q quit, space pause, r reset count)", vis)
                        shown = True
                    except cv2.error:
                        # opencv-python-headless has no GUI: carry on as if --no-display was given
                        print("no window support in this OpenCV build, running headless", flush=True)
                        args.no_display = True
                if shown and not args.no_display:
                    key = cv2.waitKey(0 if paused else 1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord(" "):
                        paused = not paused
                    if key == ord("r"):
                        tracker.reset_count()

            frame_idx += 1
            prev_t = t
            if args.max_frames and frame_idx >= args.max_frames:
                break
            ok, frame = cap.read()
    except KeyboardInterrupt:
        print("interrupted, writing the logs of what was processed", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if shown:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        summary = {
            "frames": frame_idx,
            "video_seconds": 0.0 if prev_t is None else round(prev_t + 1.0 / fps, 2),
            "objects_passed": tracker.count,
            "avg_processing_ms_per_frame": round(1000 * total_proc / max(1, frame_idx), 2),
            "processing_fps": round(frame_idx / max(1e-6, total_proc), 1),
            "strip_size_px": [view.W, view.H],
        }
        print(json.dumps(summary, indent=2))
        if args.log_dir:
            write_logs(args.log_dir, tracker, belt_rows, summary)
            if cfg.get("fg_mode", "rows") == "colour":
                # where across the belt each count happened (which lane), colour mode only
                with open(os.path.join(args.log_dir, "count_events_cy.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["time_s", "track_id", "count", "strip_y_px"])
                    for i, ((te, tid, _), cy) in enumerate(zip(tracker.events, tracker.event_cy), 1):
                        w.writerow([round(te, 4), tid, i, round(cy, 1)])


if __name__ == "__main__":
    main()
