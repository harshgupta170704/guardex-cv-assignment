#!/usr/bin/env python3
"""
Live camera version of Task 2: show the camera ONE example of a product, then it finds
everything that looks like that example in every frame. No detector, no training.

  python live_demo.py --labels apple orange

Keys (window must be focused):
  1, 2, ...  freeze the frame and draw a box around an example of that product (ENTER).
             Press again to ADD another example (another apple, the other side of it).
  h          draw a box around something to IGNORE: the hand holding it, your face,
             a wall of the same colour (can be pressed several times)
  c          forget everything taught so far
  m          show / hide the pixel map (what each pixel was labelled as)
  s          save a snapshot to snapshots/ at the repo root (annotated .jpg + raw .png)
  q / Esc    quit

Without a camera (for testing): teach from a still image, run on a video or image:
  python live_demo.py --labels apple --teach-image frame.jpg --exemplars ex.json \
                      --source clip.mp4 --no-display --out result.mp4
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

import find_objects as fo

WIN = "live: 1, 2, ... teach product | h ignore (hand, face) | c clear | m pixel map | s snapshot | q quit"


def is_ignore(label):
    return label.lower() in fo.IGNORE_LABELS


class LiveFinder:
    def __init__(self, labels, profile="live", max_side=640):
        self.labels = list(labels)
        self.profile = profile
        self.max_side = max_side
        self.models = {}       # label -> list of models (one per taught example)
        self.bg_parts = []     # background colour histograms from teach frames
        self.ignore = []       # colour histograms of things to ignore (hand, face, wall)
        self.ref_grid = None   # coarse brightness of the first teach frame

    def prep(self, frame):
        return fo.prepare(frame, self.max_side, smooth=5)

    # -- exposure ----------------------------------------------------------------------
    @staticmethod
    def _grid(frame):
        return cv2.resize(frame, (8, 6), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32) + 1.0

    def _normalise(self, frame):
        """Undo a change of light or webcam auto-exposure since teaching. A lighting change
        moves every cell of an 8x6 grid by about the same factor; the product moving around
        changes only a few cells, so the median ratio ignores it. If the cells disagree a
        lot, the scene itself changed, and nothing is touched."""
        if self.ref_grid is None:
            return frame
        r = (self.ref_grid / self._grid(frame)).mean(axis=1)
        q1, q3 = np.percentile(np.log(r), [25, 75])
        if q3 - q1 > 0.25:
            return frame
        gain = float(np.clip(np.median(r), 0.6, 1.8))
        if abs(gain - 1.0) < 0.06:
            return frame
        return np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    # -- teaching ----------------------------------------------------------------------
    def teach(self, frame, label, box):
        if self.ref_grid is None:
            self.ref_grid = self._grid(frame)
        p = self.prep(frame)
        if is_ignore(label):
            b = [int(round(v * p["scale"])) for v in box]
            mask, ring = fo.exemplar_mask(p["work"], b)
            self.ignore.append(fo.lab_hist(p["lab"], mask))
            self.bg_parts.append(fo.lab_hist(p["lab"], ring))
            return
        models, bg = fo.learn(p, [{"label": label, "box": box}], trim=True)
        self.models.setdefault(label, []).append(models[0])
        if label not in self.labels:
            self.labels.append(label)
        self.bg_parts.append(bg)
        # everything else in view while teaching (face, shirt, wall) is not the product
        b = fo.clip_box([int(round(v * p["scale"])) for v in box], p["lab"].shape)
        out = fo.outside_box(p["lab"].shape, b)
        if cv2.countNonZero(out) > 0.15 * out.size:
            self.bg_parts.append(fo.lab_hist(p["lab"], out))

    def clear(self):
        self.models, self.bg_parts, self.ignore, self.ref_grid = {}, [], [], None

    def all_models(self):
        return [m for l in self.labels for m in self.models.get(l, [])]

    def one_model_per_label(self):
        return [self.models[l][0] for l in self.labels if self.models.get(l)]

    # -- finding -----------------------------------------------------------------------
    def find(self, frame):
        p = self.prep(self._normalise(frame))
        models = self.all_models()
        if not models:
            return p, [], [], None
        border = fo.lab_hist(p["lab"], fo.border_mask(p["lab"].shape))
        # max of the parts: each background source (taught frames, the current frame's
        # edges, the hand) competes at full strength against the products
        bg = np.maximum.reduce(self.bg_parts + self.ignore + [border])
        found, rejected, labels = fo.detect(p, models, bg, self.profile)
        fo.to_full_res(found + rejected, p["scale"])
        return p, found, rejected, labels


def overlay(frame, finder, found, rejected, labels, fps, show_map, hint):
    models = finder.one_model_per_label()
    h, w = frame.shape[:2]
    taught = ", ".join(f"{l} x{len(v)}" for l, v in finder.models.items()) or "nothing yet"
    ign = f" + ignore x{len(finder.ignore)}" if finder.ignore else ""
    lines = [hint, f"taught: {taught}{ign}   |   {fps:.1f} fps"]
    scale = min(0.5, 0.5 * w / 640)
    # the hint lines (bottom left) and the pixel map (top right) are drawn over the result:
    # work out where they go first, so draw() keeps the item tags out of those areas
    hints = []
    for i, t in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        y = h - 12 - 22 * (len(lines) - 1 - i)
        hints.append((t, y, (6, y - th - 6, tw + 8, th + 12)))
    show_map = show_map and labels is not None
    mw, mh = w // 4, h // 4
    clear = [r for _, _, r in hints] + ([(w - mw - 9, 7, mw + 2, mh + 2)] if show_map else [])
    out = fo.draw(frame, found, rejected, models, 1000.0 / max(fps, 1e-3), clear) if models else frame.copy()
    if show_map:
        all_m = finder.all_models()
        cols = np.array([(60, 60, 60)] + [fo.PALETTE[finder.labels.index(m["label"]) % len(fo.PALETTE)]
                                          for m in all_m] + [(255, 255, 255)], np.uint8)
        m = cv2.resize(cols[labels], (mw, mh), interpolation=cv2.INTER_NEAREST)
        out[8:8 + mh, -mw - 8:-8] = m   # top-right, away from the hint lines
        cv2.rectangle(out, (w - mw - 9, 7), (w - 7, 9 + mh), (255, 255, 255), 1)
    for t, y, (x0, y0, rw, rh) in hints:
        cv2.rectangle(out, (x0, y0), (x0 + rw, y0 + rh), (20, 20, 20), -1)
        cv2.putText(out, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def ask_box(frame, title):
    view = frame.copy()
    cv2.rectangle(view, (0, 0), (view.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(view, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    r = cv2.selectROI(WIN, view, showCrosshair=False)
    return None if r[2] < 8 or r[3] < 8 else [int(v) for v in r]


def open_source(src):
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(src))
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(src))
        return cap
    if src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        return None
    return cv2.VideoCapture(src)


def read_image(path):
    img = cv2.imread(path)
    if img is None:  # cv2.imread cannot open some non-ASCII Windows paths: try via numpy
        try:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, ValueError):
            img = None
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return img


def main():
    ap = argparse.ArgumentParser(description="Live one-example object finder (classical CV)")
    ap.add_argument("--labels", nargs="+", default=["apple", "orange"])
    ap.add_argument("--source", default="0", help="camera index (default 0), video file or image")
    ap.add_argument("--teach-image", help="teach from this image instead of from the camera")
    ap.add_argument("--exemplars", help="JSON boxes for --teach-image (labels may include 'ignore' / 'hand')")
    ap.add_argument("--profile", choices=sorted(fo.PROFILES), default="live")
    ap.add_argument("--mirror", action="store_true", help="flip the camera image like a mirror")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", help="save the annotated video / image here")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    if args.teach_image and not args.exemplars:
        ap.error("--teach-image needs --exemplars")

    finder = LiveFinder([l for l in args.labels if not is_ignore(l)], args.profile)
    if args.teach_image:
        img = read_image(args.teach_image)
        exemplars = fo.read_exemplars(args.exemplars)
        try:
            for ex in exemplars:
                finder.teach(img, ex["label"], ex["box"])
        except ValueError as e:
            raise SystemExit(f"could not learn from {args.exemplars}: {e}")

    cap = open_source(args.source)
    still = read_image(args.source) if cap is None else None
    if cap is not None and not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    out_is_image = bool(args.out) and args.out.lower().endswith((".jpg", ".jpeg", ".png"))
    if args.out:  # make the folder now, not after the whole run
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    writer, n, show_map, fps, shown = None, 0, False, 0.0, False
    found, rejected = [], []
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    snap_dir = os.path.join(repo_root, "snapshots")
    keys = ", ".join(f"{i + 1} = {l}" for i, l in enumerate(finder.labels[:3]))
    hint = f"teach: {keys}, h = ignore hand/face"
    while True:
        if cap is None:
            ok, frame = True, still.copy()
        else:
            ok, frame = cap.read()
        if not ok or frame is None:
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)
        t0 = time.perf_counter()
        _, found, rejected, labels = finder.find(frame)
        dt = time.perf_counter() - t0
        fps = 1.0 / max(dt, 1e-4) if fps == 0 else 0.8 * fps + 0.2 / max(dt, 1e-4)
        vis = overlay(frame, finder, found, rejected, labels, fps, show_map, hint)
        if args.out:
            if out_is_image:
                if not cv2.imwrite(args.out, vis):
                    raise SystemExit(f"cannot write {args.out}")
            else:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                             (vis.shape[1], vis.shape[0]))
                    if not writer.isOpened():
                        raise SystemExit(f"cannot write video {args.out} (try a .mp4 name)")
                writer.write(vis)
        n += 1
        if args.no_display:
            if cap is None or (args.max_frames and n >= args.max_frames):
                break
            continue
        try:
            cv2.imshow(WIN, vis)
        except cv2.error:
            if shown:
                raise
            # opencv-python-headless has no windows at all: say so instead of a traceback
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            raise SystemExit("this OpenCV cannot open a window (opencv-python-headless?): run again with "
                             "--no-display, and --out result.mp4 (or .jpg) to save the annotated result") from None
        shown = True
        key = cv2.waitKey(1 if cap is not None else 30) & 0xFF
        if key in (ord("q"), 27):
            break
        if ord("1") <= key <= ord("9") and key - ord("1") < len(finder.labels):
            label = finder.labels[key - ord("1")]
            box = ask_box(frame, f"draw a box around one {label}, then ENTER  (c = cancel)")
            if box:
                try:
                    finder.teach(frame, label, box)
                except ValueError as e:
                    print("teach failed:", e)
        elif key == ord("h"):
            box = ask_box(frame, "draw a box around your HAND (or face, or wall) to ignore, then ENTER")
            if box:
                try:
                    finder.teach(frame, "ignore", box)
                except ValueError as e:
                    print("teach failed:", e)
        elif key == ord("c"):
            finder.clear()
        elif key == ord("m"):
            show_map = not show_map
        elif key == ord("s"):
            os.makedirs(snap_dir, exist_ok=True)
            stamp = int(time.time())
            path = os.path.join(snap_dir, f"snap_{stamp}.jpg")
            cv2.imwrite(path, vis)
            cv2.imwrite(os.path.join(snap_dir, f"snap_{stamp}_raw.png"), frame)  # for re-testing offline
            print("saved", path)
        if args.max_frames and n >= args.max_frames:
            break
    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    if shown:
        try:
            cv2.destroyAllWindows()
        except cv2.error:  # opencv-python-headless has no windows to close
            pass
    if n == 0:
        raise SystemExit(f"no frames from {args.source} (camera busy in another app, or wrong index?)")
    counts = {}
    for f in found:
        counts[f["label"]] = counts.get(f["label"], 0) + 1
    print(json.dumps({"frames": n, "last_frame_counts": counts, "fps": round(fps, 1),
                      "rejected_last_frame": [r["why"] for r in rejected]}))


if __name__ == "__main__":
    main()
