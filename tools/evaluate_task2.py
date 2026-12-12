#!/usr/bin/env python3
"""Scores find_objects.py output (<out>.json) against ground truth boxes.

  python evaluate_task2.py --gt synthetic_fruit_gt.json --pred result.json
"""
import argparse
import json


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()
    gt = json.load(open(args.gt))
    pred = json.load(open(args.pred))["detections"]
    classes = sorted({p["label"] for p in pred} | {g["label"] for g in gt if g["label"] in ("apple", "orange")})
    used = set()
    for c in classes:
        gts = [g for g in gt if g["label"] == c]
        ps = sorted([p for p in pred if p["label"] == c], key=lambda p: -p["score"])
        tp = 0
        for p in ps:
            best, bj = 0, None
            for j, g in enumerate(gts):
                if (c, j) in used:
                    continue
                v = iou(p["box"], g["box"])
                if v > best:
                    best, bj = v, j
            if bj is not None and best >= args.iou:
                used.add((c, bj))
                tp += 1
        print(f"{c:7s} true {len(gts)}  found {len(ps)}  correct {tp}  "
              f"precision {tp / max(1, len(ps)):.2f}  recall {tp / max(1, len(gts)):.2f}")
    decoys = [g for g in gt if g["label"] not in classes]
    for d in decoys:
        hits = [p["label"] for p in pred if iou(p["box"], d["box"]) > 0.3]
        print(f"decoy {d['label']:6s} {'WRONGLY found as ' + ', '.join(hits) if hits else 'correctly ignored'}")


if __name__ == "__main__":
    main()
