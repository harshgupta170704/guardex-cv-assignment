#!/usr/bin/env python3
"""
Task 2: find every instance of a new product without any object detector.

No YOLO / SSD / R-CNN / DETR / SAM / VLM, no training. The operator marks ONE example of
each product with a box (or passes the boxes in a JSON file). From that single example the
program learns what the product looks like, and then:

  1. SEARCH     every pixel gets a label by colour (histogram likelihood: the example's
                Lab colour histogram against the background's, the most likely one wins)
  2. SEPARATE   touching / overlapping items are split with a distance transform: two
                round things that touch have two "hills" with a saddle between them
  3. DESCRIBE   every candidate region gets a descriptor: colour histogram (Lab),
                texture histogram (LBP), size and shape (circularity, solidity, aspect)
  4. DECIDE     a region counts as a match only if colour, texture, size and shape are all
                close to the example; anything else (a red cup next to the apples) is
                rejected and drawn grey

Usage:
  python find_objects.py --image fruit.jpg --select apple orange      (draw one box per label)
  python find_objects.py --image fruit.jpg --exemplars exemplars.json --out result.jpg
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

L_BINS, A_BINS, B_BINS = 6, 24, 24
PALETTE = [(40, 40, 230), (0, 150, 255), (60, 200, 60), (230, 140, 30), (200, 60, 200), (0, 220, 220)]


# --------------------------------------------------------------------------------------
# Descriptors
# --------------------------------------------------------------------------------------
def lab_hist(lab, mask, normalise=True):
    """3D Lab histogram, coarse in L (lighting) and fine in a,b (the actual colour)."""
    h = cv2.calcHist([lab], [0, 1, 2], mask, [L_BINS, A_BINS, B_BINS], [0, 256, 0, 256, 0, 256])
    h = h.astype(np.float32)
    # one example is all we have: blur the histogram so nearby colours also count
    for i in range(L_BINS):
        h[i] = cv2.GaussianBlur(h[i], (5, 5), 1.0)
    h = 0.25 * np.roll(h, 1, 0) + 0.5 * h + 0.25 * np.roll(h, -1, 0)
    return h / max(1e-9, float(h.sum())) if normalise else h


def bins_of(lab):
    return ((lab[..., 0].astype(np.int32) * L_BINS) >> 8, (lab[..., 1].astype(np.int32) * A_BINS) >> 8,
            (lab[..., 2].astype(np.int32) * B_BINS) >> 8)


def outside_box(shape, box, pad_frac=0.1):
    x, y, w, h = box
    pad = int(pad_frac * max(w, h))
    out = np.full(shape[:2], 255, np.uint8)
    out[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 0
    return out


def trim_example(lab, mask, box, factor=1.5):
    """Removes from the example the colours that belong to the rest of the scene.

    Holding a product up to a camera, the box around it also catches the hand (and maybe
    a bit of wall). GrabCut cannot know the hand is not part of the product. But the same
    skin colour is all over the rest of the frame (the face, the arm), while the product's
    own colour is mostly inside the box. So: a colour that appears more than `factor`
    times as often outside the box as inside the example is not the product."""
    out = outside_box(lab.shape, box)
    if cv2.countNonZero(out) < 0.15 * out.size:
        return mask  # the box is most of the frame: nothing to compare with
    inside = lab_hist(lab, mask, normalise=False)
    outside = lab_hist(lab, out, normalise=False)
    idx = bins_of(lab)
    keep = ((outside[idx] <= factor * inside[idx]) & (mask > 0)).astype(np.uint8) * 255
    keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(keep)
    if n < 2:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = np.where(lbl == k, 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(keep, cnts, -1, 255, cv2.FILLED)
    keep &= mask
    if cv2.countNonZero(keep) < 0.3 * cv2.countNonZero(mask):
        return mask  # trimming would remove most of it: the product's colour is everywhere
    return keep


def lbp_codes(gray):
    """Rotation-invariant uniform LBP (8 neighbours, 10 codes): smooth skin vs dimpled peel."""
    g = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.int16)
    p = np.pad(g, 1, mode="edge")
    c = p[1:-1, 1:-1]
    nb = [p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2]]
    bits = np.stack([(n >= c + 2) for n in nb]).astype(np.uint8)
    ones = bits.sum(0)
    trans = (bits != np.roll(bits, 1, axis=0)).sum(0)
    return np.where(trans <= 2, ones, 9).astype(np.uint8)


def lbp_hist(codes, mask):
    h = np.bincount(codes[mask > 0].ravel(), minlength=10).astype(np.float32)
    return h / max(1.0, float(h.sum()))


def shape_of(mask, origin=(0, 0)):
    """Size and shape of the mask's largest outline; `origin` shifts the outline to frame
    coordinates when the mask is a crop."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=tuple(origin))
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    hull_c = cv2.convexHull(c)
    hull = float(cv2.contourArea(hull_c))
    hull_per = float(cv2.arcLength(hull_c, True))
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    # outline roundness is measured on the convex hull: a real photo gives ragged mask
    # edges (glare, shadow, peel texture) and a perimeter-based measure collapses on them.
    # Dents and bites are still caught by solidity (area / hull area).
    return {"area": area, "circularity": 4 * np.pi * hull / max(1.0, hull_per * hull_per),
            "solidity": area / max(1.0, hull), "aspect": min(w, h) / max(1.0, max(w, h)), "contour": c}


def describe(lab, codes, mask, origin=(0, 0)):
    s = shape_of(mask, origin)
    return {"lab": lab_hist(lab, mask), "lbp": lbp_hist(codes, mask), **s}


def chi2(a, b):
    return 0.5 * float(np.sum((a - b) ** 2 / (a + b + 1e-9)))


# --------------------------------------------------------------------------------------
# Learning from one example per product
# --------------------------------------------------------------------------------------
def clip_box(box, shape, min_side=6):
    """Keeps an example box inside the image; refuses boxes too small to learn from."""
    x, y, w, h = [int(round(v)) for v in box]
    H, W = shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < min_side or y1 - y0 < min_side:
        raise ValueError(f"example box {list(box)} is too small or outside the {W}x{H} image")
    return x0, y0, x1 - x0, y1 - y0


def exemplar_mask(img, box):
    """Separates the product from the background inside the operator's box (GrabCut:
    a graph cut on colour, not a detector). Falls back to an ellipse if it fails."""
    x, y, w, h = clip_box(box, img.shape)
    H, W = img.shape[:2]
    pad = int(0.25 * max(w, h))
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = img[y0:y1, x0:x1]
    m = np.zeros(crop.shape[:2], np.uint8)
    rect = (x - x0, y - y0, w, h)
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.setRNGSeed(0)  # GrabCut starts from a random k-means: same box -> same model, always
        cv2.grabCut(crop, m, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg = np.zeros(crop.shape[:2], np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(lbl == k, 255, 0).astype(np.uint8)
    if cv2.countNonZero(fg) < 0.3 * w * h:
        fg = np.zeros(crop.shape[:2], np.uint8)
        cv2.ellipse(fg, (rect[0] + w // 2, rect[1] + h // 2), (int(w * 0.45), int(h * 0.45)), 0, 0, 360, 255, -1)
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = fg
    ring = np.zeros((H, W), np.uint8)
    ring[y0:y1, x0:x1] = 255
    ring[full > 0] = 0
    ring = cv2.erode(ring, np.ones((3, 3), np.uint8))
    return full, ring


# --------------------------------------------------------------------------------------
# Search -> separate -> describe -> decide
# --------------------------------------------------------------------------------------
def pixel_labels(lab, models, bg_hist, other_density):
    """Histogram-likelihood label per pixel: background, one of the products, or 'other'
    (a colour nobody has seen, e.g. a cup or the edge of a plate). Each class scores a pixel
    by how common its colour is in that class's 3-D Lab histogram (equal priors, a flat
    density for 'other'); the score maps are smoothed with a small Gaussian blur and the
    highest one wins."""
    idx_l, idx_a, idx_b = bins_of(lab)
    scores = [bg_hist[idx_l, idx_a, idx_b]]
    for m in models:
        scores.append(m["lab"][idx_l, idx_a, idx_b])
    scores.append(np.full(lab.shape[:2], other_density, np.float32))
    stack = np.stack([cv2.GaussianBlur(s.astype(np.float32), (0, 0), 2.0) for s in scores])
    return np.argmax(stack, axis=0), stack


def split_margin(radius_hint):
    """Room split_touching() needs around a blob cut out of the frame: half its widest peak
    window (the dilate below), at least the 2 px of the 5x5 distance-transform mask, plus a
    pixel of background so findContours sees the whole outline."""
    return max(2, max(3, int(0.8 * radius_hint) | 1) // 2) + 1


def split_touching(blob, radius_hint, shade=None, neck_ratio=0.72, origin=(0, 0)):
    """Same idea as the conveyor counter: one hill in the distance transform per item, join
    hills with no saddle between them (one long item), cut between the groups.

    With `shade` (brightness) the hills are also weighted by how bright the pixel is
    compared with the rest of the blob: a round item is lit in its middle and dark in the
    crevices where it presses against its neighbours, so in a tight cluster each item still
    gets its own hill (the plain distance transform peaks in the middle of the cluster).

    `blob` and `shade` may be a crop of the frame (split_margin() of room around the blob,
    top-left corner at `origin`, an even pixel): the peaks are then placed in frame
    coordinates, so the cut is exactly the one the whole frame gives. The parts come back
    the size of `blob`."""
    ox, oy = origin
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    if dmax < 0.35 * radius_hint:
        return [blob]
    relief = dist
    if shade is not None:
        vals = shade[blob > 0]
        lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
        bright = np.clip((shade - lo) / max(1e-3, hi - lo), 0, 1)
        relief = dist * (0.35 + bright)
    win = max(3, int(0.8 * min(dmax, radius_hint)) | 1)
    dil = cv2.dilate(relief, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
    rmax = float(relief.max())
    peak = ((relief >= dil - 1e-3) & (dist > 0.35 * radius_hint) & (relief > 0.3 * rmax)).astype(np.uint8)
    n, lbl, _, _ = cv2.connectedComponentsWithStats(peak, connectivity=8)
    if n <= 2:
        return [blob]
    peaks = []
    for i in range(1, n):
        py, px = np.nonzero(lbl == i)
        # centre = coordinate sum / pixel count in frame coordinates: the value OpenCV's
        # centroid has when the whole frame is labelled
        peaks.append(((int(px.sum()) + ox * len(px)) / len(px), (int(py.sum()) + oy * len(py)) / len(py),
                      min(float(dist[py, px].max()), 1.2 * radius_hint)))
    parent = list(range(len(peaks)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # We know how big ONE item is (from the example). A blob several times that size
    # must hold several items even if they press together with no visible neck, so
    # there only peaks closer than ~one radius are treated as the same item.
    crowded = cv2.countNonZero(blob) > 1.6 * np.pi * radius_hint ** 2
    h, w = dist.shape
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            x1, y1, v1 = peaks[i]
            x2, y2, v2 = peaks[j]
            sep = np.hypot(x2 - x1, y2 - y1)
            if sep < 0.8 * radius_hint:
                parent[find(i)] = find(j)
                continue
            if crowded:
                continue
            steps = int(max(abs(x2 - x1), abs(y2 - y1))) + 2
            xs = np.clip(np.linspace(x1, x2, steps).round().astype(int), ox, ox + w - 1) - ox
            ys = np.clip(np.linspace(y1, y2, steps).round().astype(int), oy, oy + h - 1) - oy
            if float(dist[ys, xs].min()) >= neck_ratio * min(v1, v2):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(peaks)):
        groups.setdefault(find(i), []).append(i)
    if len(groups) < 2:
        return [blob]
    ys, xs = np.nonzero(blob)
    fx, fy = xs + ox, ys + oy
    score = np.full((len(groups), len(xs)), np.inf, np.float32)
    for gi, members in enumerate(groups.values()):
        for m in members:
            px, py, pv = peaks[m]
            score[gi] = np.minimum(score[gi], np.hypot(fx - px, fy - py) - pv)
    owner = np.argmin(score, axis=0)
    parts = []
    for gi in range(len(groups)):
        part = np.zeros_like(blob)
        part[ys[owner == gi], xs[owner == gi]] = 255
        if cv2.countNonZero(part):
            parts.append(part)
    return parts


# How strict "counts as a match" is. A still photo can be strict. A live camera needs more
# room: the item moves closer and further away, and a hand holding it hides part of it.
PROFILES = {
    "photo": {"colour": 0.62, "size": (0.3, 3.0), "solidity": 0.15, "aspect": 0.25, "outline": 0.25,
              "texture": 0.12, "min_score": 0.5},
    "live": {"colour": 0.62, "size": (0.15, 6.0), "solidity": 0.22, "aspect": 0.30, "outline": 0.30,
             "texture": 0.16, "min_score": 0.5},
}
IGNORE_LABELS = ("ignore", "background", "hand")


def decide(cand, models, profile="photo", w_colour=0.45, w_tex=0.2, w_shape=0.2, w_size=0.15):
    """Compares a candidate with every product. Returns (best index or None, score, reasons)."""
    P = PROFILES[profile]
    best, best_score, best_why = None, -1.0, ""
    for k, m in enumerate(models):
        d_col = cv2.compareHist(cand["lab"], m["lab"], cv2.HISTCMP_BHATTACHARYYA)
        d_tex = chi2(cand["lbp"], m["lbp"])
        ratio = cand["area"] / max(1.0, m["area"])
        d_size = abs(np.log(ratio))
        d_shape = abs(cand["circularity"] - m["circularity"]) + abs(cand["aspect"] - m["aspect"])
        why = []
        if d_col > P["colour"]:
            why.append(f"colour {d_col:.2f}")
        if not (P["size"][0] <= ratio <= P["size"][1]):
            why.append(f"size x{ratio:.1f}")
        if cand["solidity"] < m["solidity"] - P["solidity"]:
            why.append(f"solidity {cand['solidity']:.2f}")
        if abs(cand["aspect"] - m["aspect"]) > P["aspect"]:
            why.append(f"proportions {cand['aspect']:.2f} vs {m['aspect']:.2f}")
        if abs(cand["circularity"] - m["circularity"]) > P["outline"]:
            why.append(f"outline {cand['circularity']:.2f} vs {m['circularity']:.2f}")
        if d_tex > P["texture"]:
            why.append(f"texture {d_tex:.2f}")
        score = 1.0 - (w_colour * d_col + w_tex * min(1.0, d_tex / P["texture"])
                       + w_shape * min(1.0, d_shape / (P["aspect"] + P["outline"]))
                       + w_size * min(1.0, d_size / np.log(P["size"][1])))
        if not why and score > best_score:
            best, best_score, best_why = k, score, ""
        elif best is None and (not best_why or len(why) < len(best_why.split(","))):
            best_why = ", ".join(why) + f" ({m['label']})"
    if best is not None and best_score < P["min_score"]:
        # every single check passed, but only just: lips next to a red apple, a patch of
        # leaves next to a green one. Too weak to call it the product.
        return None, best_score, f"weak match {best_score:.2f}"
    return best, best_score, best_why


def prepare(img, max_side=1200, smooth=7):
    """Resizes and pre-computes what every step needs: smoothed colour (Lab), brightness,
    LBP texture codes."""
    H, W = img.shape[:2]
    scale = min(1.0, float(max_side) / max(H, W))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
    work = cv2.bilateralFilter(small, smooth, 40, 7) if smooth else small  # flatten noise, keep outlines
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    codes = lbp_codes(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    return {"scale": scale, "small": small, "work": work, "lab": lab, "codes": codes}


def border_mask(shape, frac=0.03):
    m = np.zeros(shape[:2], np.uint8)
    b = max(4, int(frac * max(shape[:2])))
    m[:b], m[-b:], m[:, :b], m[:, -b:] = 255, 255, 255, 255
    return m


def learn(prep, exemplars, trim=False):
    """Learns each product from ONE example box. A box labelled 'ignore' (or 'hand',
    'background') is a negative example: its colours are added to the background, e.g. the
    hand that holds the product in front of a camera. trim=True (used by the live demo)
    drops scene colours from each example, see trim_example().

    Returns (models, bg_hist)."""
    lab, codes, work, scale = prep["lab"], prep["codes"], prep["work"], prep["scale"]
    models, bg_mask, fg_all = [], border_mask(lab.shape), np.zeros(lab.shape[:2], np.uint8)
    for ex in exemplars:
        box = [int(round(v * scale)) for v in ex["box"]]
        try:
            m, ring = exemplar_mask(work, box)
        except ValueError:
            raise ValueError(f"example box {list(ex['box'])} for '{ex['label']}' is too small "
                             f"or outside the image") from None
        bg_mask |= ring
        if ex["label"].lower() in IGNORE_LABELS:
            bg_mask |= m
            continue
        d = describe(lab, codes, m)
        if trim:
            # colours and texture from the trimmed example (no hand), size and shape from
            # the full outline: a trimmed outline is smaller, and the splitter would then cut
            # every normal-sized item in two
            mt = trim_example(lab, m, clip_box(box, lab.shape))
            d["lab"], d["lbp"] = lab_hist(lab, mt), lbp_hist(codes, mt)
        d.update({"label": ex["label"], "radius": float(np.sqrt(d["area"] / np.pi))})
        models.append(d)
        fg_all |= m
    if not models:
        raise ValueError("need at least one product example (not only 'ignore' boxes)")
    bg_mask[fg_all > 0] = 0
    return models, lab_hist(lab, bg_mask)


def detect(prep, models, bg_hist, profile="photo"):
    """Search -> separate -> describe -> decide on one prepared image.
    Returns (found, rejected, pixel_labels) in the prepared image's coordinates."""
    lab, codes = prep["lab"], prep["codes"]
    other = 0.15 / (L_BINS * A_BINS * B_BINS)  # flat density for "never seen this colour"
    labels, _ = pixel_labels(lab, models, bg_hist, other)
    shade = cv2.GaussianBlur(lab[..., 0].astype(np.float32), (0, 0),
                             max(2.0, 0.12 * float(np.mean([m["radius"] for m in models]))))
    found, rejected, k_open = [], [], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    min_frac = 0.15 if profile == "photo" else 0.06
    done = set()
    for mo in models:
        # several examples of the same product (taught twice, e.g. a red and a greener side
        # of the apple): their pixels form ONE mask, and decide() compares with all of them
        if mo["label"] in done:
            continue
        done.add(mo["label"])
        ks = [j + 1 for j, m in enumerate(models) if m["label"] == mo["label"]]
        mask = np.where(np.isin(labels, ks), 255, 0).astype(np.uint8)
        # clean-up sized from the product itself (radius learned from the example):
        # close glare holes and peel gaps, then cut thin bridges between neighbours
        kc = max(5, int(0.30 * mo["radius"]) | 1)
        ko = max(5, int(0.25 * mo["radius"]) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros_like(mask)
        cv2.drawContours(solid, cnts, -1, 255, cv2.FILLED)  # fill highlights / stems
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(solid)
        # each region is split and judged in its own box, not in the whole frame: the same
        # result, many times faster when there are many regions. The box keeps the room the
        # splitter's kernels need and starts on an even pixel, so the peaks inside it are
        # numbered in the same order as in the whole frame (connectedComponents scans 2x2
        # blocks).
        pad = split_margin(mo["radius"])
        H, W = solid.shape
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_frac * mo["area"]:
                continue
            x, y, w, h = (int(v) for v in stats[i, :4])
            x0, y0 = max(0, x - pad) & ~1, max(0, y - pad) & ~1
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            blob = np.where(lbl[y0:y1, x0:x1] == i, 255, 0).astype(np.uint8)
            sub_lab, sub_codes = lab[y0:y1, x0:x1], codes[y0:y1, x0:x1]
            parts = split_touching(blob, mo["radius"], shade[y0:y1, x0:x1], origin=(x0, y0))
            items = [it for it in (judge(sub_lab, sub_codes, part, models, profile, min_frac * mo["area"], (x0, y0))
                                   for part in parts) if it is not None]
            if len(parts) > 1 and not any("label" in it for it in items):
                # the split cut ONE item in two (a highlight and a shadow make two peaks on a
                # single apple held close to the camera): try the blob whole before giving up
                whole = judge(sub_lab, sub_codes, blob, models, profile, 0, (x0, y0))
                if whole is not None and "label" in whole:
                    items = [whole]
            for it in items:
                (found if "label" in it else rejected).append(it)
    return suppress_overlaps(found), rejected, labels


def judge(lab, codes, part, models, profile, min_area, origin=(0, 0)):
    """Describes one region and decides what it is. `lab`, `codes` and `part` may be a crop
    of the frame with its top-left corner at `origin`: box and outline come back in frame
    coordinates."""
    if cv2.countNonZero(part) < max(1, min_area):
        return None
    cand = describe(lab, codes, part, origin)
    best, score, why = decide(cand, models, profile)
    x, y, w, h = cv2.boundingRect(cand["contour"])
    item = {"box": [x, y, w, h], "contour": cand["contour"], "score": score}
    if best is None:
        item["why"] = why
    else:
        item["label"] = models[best]["label"]
    return item


def suppress_overlaps(found, max_shared=0.5):
    """One fruit can be split between two products' pixels (the shaded side of an orange
    looks like a red apple). Keep the stronger one when two different labels claim mostly
    the same place."""
    def shared(a, b):
        ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        return ix * iy / float(max(1, min(a[2] * a[3], b[2] * b[3])))
    kept = []
    for it in sorted(found, key=lambda d: -d["score"]):
        if all(k["label"] == it["label"] or shared(k["box"], it["box"]) <= max_shared for k in kept):
            kept.append(it)
    return kept


def to_full_res(items, scale):
    inv = 1.0 / scale
    for it in items:
        it["box"] = [int(round(v * inv)) for v in it["box"]]
        it["contour"] = (it["contour"].astype(np.float32) * inv).astype(np.int32)
    return items


def run(img, exemplars, debug_dir=None, profile="photo"):
    t0 = time.perf_counter()
    prep = prepare(img)
    models, bg_hist = learn(prep, exemplars)
    found, rejected, labels = detect(prep, models, bg_hist, profile)
    ms = 1000 * (time.perf_counter() - t0)
    to_full_res(found + rejected, prep["scale"])

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        # one colour per label (as in draw()), also when a label has several examples
        names = label_list(models)
        cols = np.array([(60, 60, 60)] + [PALETTE[names.index(m["label"]) % len(PALETTE)] for m in models]
                        + [(255, 255, 255)], np.uint8)
        cv2.imwrite(os.path.join(debug_dir, "1_pixel_labels.png"), cols[labels])
        ex_vis = prep["small"].copy()
        for mo in models:
            cv2.drawContours(ex_vis, [mo["contour"]], -1, (0, 255, 0), 2)
        cv2.imwrite(os.path.join(debug_dir, "0_exemplar_masks.png"), ex_vis)
    return found, rejected, models, ms


def label_list(models):
    """Product labels in the order they were taught, each once (a label can have several
    examples): the index in this list picks the label's colour."""
    return list(dict.fromkeys(m["label"] for m in models))


def _clear_of(r, taken):
    x, y, w, h = r
    return all(x > tx + tw or tx > x + w or y > ty + th or ty > y + h for tx, ty, tw, th in taken)


def place_tag(box, size, taken, shape):
    """Where an item's tag of `size` (w, h) goes: above its box, else inside the top of the
    box, else below it, else further up or down and a little to the side; never over an
    earlier tag or another `taken` area, never outside the image. Returns (x, y) and adds
    the tag to `taken`."""
    x, y, w, h = box
    tw, th = size
    H, W = shape[:2]
    right = max(0, W - 1 - tw)  # the furthest right a tag can start inside the image
    xs = [min(max(0, v), right) for v in (x, x + w - tw)]  # tag flush with the box's left or right
    sideways = [min(max(0, v), right) for v in (x - tw // 2, x + w - tw // 2, x - tw, x + w)]
    ys = [y - th, y, y + h]  # above the box, inside its top, below it
    further = [v for k in range(1, 6) for v in (y - th - k * (th + 1), y + h + k * (th + 1))]
    spots = [(tx, ty) for ty in ys for tx in xs] + [(tx, ty) for ty in ys + further for tx in xs + sideways]
    tx, ty = next(((tx, ty) for tx, ty in spots if 0 <= ty <= H - 1 - th and _clear_of((tx, ty, tw, th), taken)),
                  (xs[0], min(max(0, y - th), max(0, H - 1 - th))))  # crowded out: above the box after all
    taken.append((tx, ty, tw, th))
    return tx, ty


def draw(img, found, rejected, models, ms, keep_clear=()):
    """The result image: outlines, a tag per item, the counts. `keep_clear` lists areas
    (x, y, w, h) the caller draws over afterwards (the live demo's hint lines and pixel map):
    no tag goes there."""
    out = img.copy()
    labels = label_list(models)
    th = max(1, int(round(max(img.shape[:2]) / 700)))
    fs = 0.5 * th
    font = cv2.FONT_HERSHEY_SIMPLEX
    for it in rejected:
        cv2.drawContours(out, [it["contour"]], -1, (150, 150, 150), th, cv2.LINE_AA)
    counters = {l: 0 for l in labels}
    order = sorted(found, key=lambda d: (d["box"][1] // 80, d["box"][0]))
    for it in order:
        col = PALETTE[labels.index(it["label"]) % len(PALETTE)]
        counters[it["label"]] += 1
        it["name"] = f"{it['label']} {counters[it['label']]}"
        cv2.drawContours(out, [it["contour"]], -1, col, 2 * th, cv2.LINE_AA)
        x, y, w, h = it["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, th)
    taken = [tuple(r) for r in keep_clear]
    lines = [f"{l}: {counters[l]}" for l in labels] + [f"no detector, no training  |  {ms:.0f} ms on CPU"]
    y = 14
    for i, line in enumerate(lines):
        (tw, tht), _ = cv2.getTextSize(line, font, fs * 1.2, th)
        cv2.rectangle(out, (8, y - 4), (20 + tw, y + tht + 8), (25, 25, 25), -1)
        taken.append((8, y - 4, 12 + tw, tht + 12))
        col = PALETTE[i % len(PALETTE)] if i < len(labels) else (220, 220, 220)
        cv2.putText(out, line, (14, y + tht + 2), font, fs * 1.2, col, th, cv2.LINE_AA)
        y += tht + 16
    # tags last, so no outline crosses one, and each where it covers no earlier tag
    tags = [(it, f"{it['name']}  {it['score']:.2f}", fs, PALETTE[labels.index(it["label"]) % len(PALETTE)],
             (255, 255, 255)) for it in order]
    tags += [(it, "not a match", fs * 0.9, (25, 25, 25), (150, 150, 150)) for it in rejected]
    for it, text, scale, fill, ink in tags:
        (tw, tht), base = cv2.getTextSize(text, font, scale, th)
        x, y = place_tag(it["box"], (tw + 8, tht + 10), taken, out.shape)
        cv2.rectangle(out, (x, y), (x + tw + 8, y + tht + 10), fill, -1)
        cv2.putText(out, text, (x + 4, y + 5 + tht - base), font, scale, ink, th, cv2.LINE_AA)
    return out


def read_exemplars(path):
    """The example boxes from a JSON file, with a plain message (not a traceback) when the
    file is missing or is not JSON."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except OSError as e:
        raise SystemExit(f"cannot read the exemplars file {path}: {e.strerror or e}") from None
    except ValueError as e:  # bad JSON, or not UTF-8 text
        raise SystemExit(f"the exemplars file {path} is not valid JSON: {e}") from None


def select_exemplars(img, labels):
    exemplars = []
    s = min(1.0, 1280.0 / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=s, fy=s)
    for lab in labels:
        try:
            r = cv2.selectROI(f"draw a box around ONE {lab}, then press ENTER", view, showCrosshair=False)
            cv2.destroyAllWindows()
        except cv2.error:
            # opencv-python-headless has no windows at all
            raise SystemExit("--select needs OpenCV with window support; pass the boxes with "
                             "--exemplars instead") from None
        if r[2] == 0 or r[3] == 0:
            raise SystemExit("no box drawn")
        exemplars.append({"label": lab, "box": [int(round(v / s)) for v in r]})
    return exemplars


def main():
    ap = argparse.ArgumentParser(description="Find every instance of a product from one example, classical CV only")
    ap.add_argument("--image", required=True)
    ap.add_argument("--exemplars", help='JSON list: [{"label": "apple", "box": [x, y, w, h]}, ...]')
    ap.add_argument("--select", nargs="+", metavar="LABEL", help="draw one example box per label")
    ap.add_argument("--out", default="result.jpg")
    ap.add_argument("--debug-dir")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="photo",
                    help="how strict a match is: photo (default) or live (item moves, hand covers part)")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    # the result image and .json (and the --select boxes) go next to --out: check the name
    # and make the folder before the work starts, not after it (run() makes --debug-dir)
    if not cv2.haveImageWriter(args.out):
        raise SystemExit(f"--out {args.out}: give an image file name (.jpg or .png)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.select:
        exemplars = select_exemplars(img, args.select)
        path = os.path.splitext(args.out)[0] + "_exemplars.json"
        json.dump(exemplars, open(path, "w"), indent=2)
        print(f"saved the example boxes to {path} (reuse with --exemplars)")
    elif args.exemplars:
        exemplars = read_exemplars(args.exemplars)
    else:
        raise SystemExit("give --select LABEL ... or --exemplars file.json")

    found, rejected, models, ms = run(img, exemplars, args.debug_dir, args.profile)
    out = draw(img, found, rejected, models, ms)
    if not cv2.imwrite(args.out, out):  # imwrite returns False instead of raising
        raise SystemExit(f"cannot write {args.out}")
    result = {"image": os.path.basename(args.image), "processing_ms": round(ms, 1),
              "counts": {m["label"]: sum(1 for f in found if f["label"] == m["label"]) for m in models},
              "detections": [{"label": f["label"], "name": f.get("name"), "box": f["box"],
                              "score": round(f["score"], 3)} for f in found],
              "rejected": [{"box": r["box"], "reason": r["why"]} for r in rejected]}
    json.dump(result, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=2)
    print(json.dumps({k: result[k] for k in ("counts", "processing_ms")}), f"rejected={len(rejected)}")


if __name__ == "__main__":
    main()
