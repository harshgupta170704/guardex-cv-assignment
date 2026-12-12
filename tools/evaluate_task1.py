#!/usr/bin/env python3
"""Scores the conveyor counter's logs against a synthetic clip's ground truth.

  python evaluate_task1.py --gt synthetic_belt_gt.json --logs out_logs/
"""
import argparse
import csv
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--logs", required=True)
    args = ap.parse_args()
    gt = json.load(open(args.gt))
    events = list(csv.DictReader(open(f"{args.logs}/count_events.csv")))
    belt = list(csv.DictReader(open(f"{args.logs}/belt_speed.csv")))

    print(f"COUNT     true {gt['count']:3d}   counted {len(events):3d}   error {len(events) - gt['count']:+d}")

    # match each true crossing to the nearest count event in time (each event used once)
    used, errs, rows = set(), [], []
    for c in gt["crossings"]:
        best, bj = 1e9, None
        for j, e in enumerate(events):
            dt = abs(float(e["time_s"]) - c["t"])
            if j not in used and dt < best:
                best, bj = dt, j
        if bj is not None and best <= 1.0:
            used.add(bj)
            sp = events[bj]["speed_cm_s"]
            if sp:
                errs.append(abs(float(sp) - c["speed_cm_s"]))
                rows.append((c["id"], c["speed_cm_s"], float(sp)))
    slip = set(gt.get("slipping_object_ids", []))
    print(f"MATCHED   {len(used)}/{gt['count']} true crossings matched to a count event within 1 s")
    if errs:
        print(f"OBJ SPEED mean abs error {np.mean(errs):.2f} cm/s, max {np.max(errs):.2f} cm/s "
              f"(at the moment of counting)")
    for oid, true_s, est in rows:
        if oid in slip:
            print(f"          slipping object #{oid}: true {true_s:.1f} cm/s, measured {est:.1f} cm/s")

    gt_t = np.array([b["t"] for b in gt["belt"]])
    gt_v = np.array([b["belt_speed_cm_s"] for b in gt["belt"]])
    e_known, n_unknown, by_src = [], 0, {}
    for r in belt:
        t = float(r["time_s"])
        if t < 1.0:
            continue
        true_v = float(np.interp(t, gt_t, gt_v))
        if r["belt_speed_cm_s"] in ("", "None"):
            n_unknown += 1
            continue
        err = abs(float(r["belt_speed_cm_s"]) - true_v)
        e_known.append(err)
        by_src.setdefault(r["source"], []).append(err)
    if e_known:
        print(f"BELT      mean abs error {np.mean(e_known):.2f} cm/s, 95th pct {np.percentile(e_known, 95):.2f} cm/s, "
              f"unknown {n_unknown}/{len(e_known) + n_unknown} samples")
        for s, v in by_src.items():
            print(f"          from {s:13s}: {len(v):3d} samples, mean abs error {np.mean(v):.2f} cm/s")
    states = [r["state"] for r in belt]
    stopped = [float(r["time_s"]) for r in belt if r["state"] == "STOPPED"]
    if stopped:
        true_stop = gt.get("stop_window_s")   # written by make_synthetic_conveyor.py
        note = f" (true stop {true_stop[0]:.1f}s to {true_stop[1]:.1f}s)" if true_stop else ""
        print(f"STOPPED   reported from {min(stopped):.1f}s to {max(stopped):.1f}s{note}")
    print(f"STATES    {sorted(set(states))}")


if __name__ == "__main__":
    main()
