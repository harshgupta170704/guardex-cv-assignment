#!/usr/bin/env python3
"""
One-time calibration for the conveyor counter.

Click the 4 corners of a stretch of belt whose real size you know, in this order:
  1. upstream corner on the FAR edge      (where objects come in)
  2. downstream corner on the FAR edge    (where objects leave)
  3. downstream corner on the NEAR edge
  4. upstream corner on the NEAR edge

The tool shows the top-down view so you can check it: objects must move left -> right.
Keys: r = redo points, f = flip direction, s = save, q = quit.

Usage:
  python calibrate.py --source belt.mp4 --length-cm 60 --width-cm 30 --out belt_config.json
  python calibrate.py --source belt.mp4 --length-cm 60 --width-cm 30 --out belt_config.json \
                      --points "102,220;980,190;1100,520;60,600"      (no clicking)

Objects thinner than --min-object-cm (default 2) or smaller than --min-area-cm2 (default 6)
are ignored as belt seams and dust. For pens, coins or batteries lower both, e.g.
  --min-object-cm 1 --min-area-cm2 1.5
Lower limits also count printed marks, splices and seams on the belt as objects: on the
synthetic textured clip (tools/make_synthetic_conveyor.py defaults) these two values count
55 instead of 16. On a marked belt keep the defaults if the objects allow it.
conveyor_counter.py takes the same two flags to override the saved values.
"""
import argparse
import json
import os

import cv2
import numpy as np

HELP = ["1: upstream, far edge", "2: downstream, far edge", "3: downstream, near edge",
        "4: upstream, near edge"]
NO_WINDOW = ("this OpenCV build cannot open windows (opencv-python-headless?), so the corners cannot "
             'be clicked. Give them instead with --points "x,y;x,y;x,y;x,y": the pixel positions of the '
             "upstream far, downstream far, downstream near and upstream near corners, in that order")


def grab_frame(source, at_s):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if at_s > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read a frame from {source}")
    return frame


def topdown(frame, pts, length_cm, width_cm, ppcm):
    W, H = int(length_cm * ppcm), int(width_cm * ppcm)
    M = cv2.getPerspectiveTransform(np.float32(pts),
                                    np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    return cv2.warpPerspective(frame, M, (W, H))


def show(win, img):
    try:
        cv2.imshow(win, img)
    except cv2.error:
        raise SystemExit(NO_WINDOW) from None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--length-cm", type=float, required=True, help="real length of the marked stretch (1->2)")
    ap.add_argument("--width-cm", type=float, required=True, help="real width of the marked stretch (1->4)")
    ap.add_argument("--out", default="belt_config.json")
    ap.add_argument("--px-per-cm", type=float, default=5.0, help="resolution of the top-down strip")
    ap.add_argument("--count-line", type=float, default=0.6, help="where to count, 0..1 along the stretch")
    ap.add_argument("--at", type=float, default=0.0, help="take the frame at this second")
    ap.add_argument("--points", help='"x,y;x,y;x,y;x,y" to skip clicking')
    ap.add_argument("--min-object-cm", type=float, default=2.0,
                    help="smallest object thickness in cm. For pens, coins, batteries try "
                         "--min-object-cm 1 --min-area-cm2 1.5; lower limits also count printed marks, "
                         "splices and seams on the belt as objects")
    ap.add_argument("--min-area-cm2", type=float, default=6.0,
                    help="smallest object area in cm^2 (a 2 cm coin is about 3 cm^2; see --min-object-cm)")
    args = ap.parse_args()
    if args.min_object_cm <= 0 or args.min_area_cm2 <= 0:
        raise SystemExit("--min-object-cm and --min-area-cm2 must be > 0")

    frame = grab_frame(args.source, args.at)
    h, w = frame.shape[:2]

    if args.points:
        try:
            pts = [[float(v) for v in p.split(",")] for p in args.points.split(";")]
        except ValueError:
            pts = []
        if len(pts) != 4 or any(len(p) != 2 for p in pts):
            raise SystemExit(f'--points needs exactly 4 corners as "x,y;x,y;x,y;x,y", got "{args.points}"')
    else:
        pts = []
        scale = min(1.0, 1280 / w)

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
                pts.append([x / scale, y / scale])

        win = "calibrate: click the 4 belt corners"
        try:
            cv2.namedWindow(win)
            cv2.setMouseCallback(win, on_mouse)
        except cv2.error:
            raise SystemExit(NO_WINDOW) from None
        while True:
            vis = cv2.resize(frame, None, fx=scale, fy=scale)
            for i, p in enumerate(pts):
                q = (int(p[0] * scale), int(p[1] * scale))
                cv2.circle(vis, q, 6, (0, 255, 255), -1)
                cv2.putText(vis, str(i + 1), (q[0] + 8, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 255), 2)
            if len(pts) > 1:
                cv2.polylines(vis, [np.int32(np.array(pts) * scale)], len(pts) == 4, (255, 200, 0), 2)
            msg = f"click {HELP[len(pts)]}" if len(pts) < 4 else "s = save, r = redo, f = flip direction"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(vis, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            show(win, vis)
            if len(pts) == 4:
                td = topdown(frame, pts, args.length_cm, args.width_cm, args.px_per_cm)
                cv2.arrowedLine(td, (10, td.shape[0] // 2), (min(td.shape[1] - 10, 120), td.shape[0] // 2),
                                (0, 0, 255), 2, tipLength=0.3)
                show("top-down check: objects must move left -> right", td)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("r"):
                pts.clear()
                try:
                    cv2.destroyWindow("top-down check: objects must move left -> right")
                except cv2.error:
                    pass
            elif key == ord("f") and len(pts) == 4:
                pts[:] = [pts[1], pts[0], pts[3], pts[2]]
            elif key == ord("s") and len(pts) == 4:
                break
            elif key == ord("q"):
                raise SystemExit("not saved")
        cv2.destroyAllWindows()

    cfg = {
        "frame_size": [w, h],
        "belt_quad": [[round(x, 1), round(y, 1)] for x, y in pts],
        "belt_length_cm": args.length_cm,
        "belt_width_cm": args.width_cm,
        "px_per_cm": args.px_per_cm,
        "count_line": args.count_line,
        "min_object_area_cm2": args.min_area_cm2,
        "min_object_size_cm": args.min_object_cm,
        "stop_speed_cm_s": 0.6,
        "fg_k": 3.5,
        "fg_min_thresh": 9.0,
        "track_gate_cm": 4.0,
        "coast_seconds": 0.5,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    cv2.imwrite(args.out.rsplit(".", 1)[0] + "_topdown.png",
                topdown(frame, pts, args.length_cm, args.width_cm, args.px_per_cm))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
