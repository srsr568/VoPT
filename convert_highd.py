"""Convert highD v1.0 to the 50-column STDAN/NGSIM MATLAB v5 schema."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numba import njit
from scipy.io import savemat

FT = 0.3048
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "highD"
FILES = {"val": "ValSet.mat", "train": "TrainSet.mat", "test": "TestSet.mat"}
VALIDATION = {6, 7, 24, 28, 43, 45, 50, 54, 57}
TEST = {1, 15, 20, 21, 25, 29, 36, 49, 55}


@njit
def fill_grid(rows, order, direction):
    # order by frame then vehicle ID, as in the MATLAB nested frame scan.
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and rows[order[end], 2] == rows[order[start], 2]:
            end += 1
        for ii in range(start, end):
            i = order[ii]
            for jj in range(start, end):
                j = order[jj]
                if i == j or direction[i] != direction[j]:
                    continue
                lane = int(rows[j, 7] - rows[i, 7])
                distance = rows[j, 4] - rows[i, 4]
                if abs(lane) <= 1 and abs(distance) < 90 and (lane != 0 or distance != 0):
                    slot = int(np.floor((distance + 90) / 15 + 0.5))
                    rows[i, 11 + (lane + 1) * 13 + slot] = rows[j, 1]
        start = end


def one_recording(z, rec, shard):
    prefix = f"data/{rec:02d}_"
    info = pd.read_csv(z.open(prefix + "recordingMeta.csv")).iloc[0]
    assert info.frameRate == 25
    meta = pd.read_csv(z.open(prefix + "tracksMeta.csv")).set_index("id")
    cols = "id frame x y width height xVelocity yVelocity xAcceleration laneId".split()
    df = pd.read_csv(z.open(prefix + "tracks.csv"), usecols=cols)[cols]
    records, lengths, dirs = [], [], []
    # Lane 1 is nearest the median on BOTH carriageways; lane numbers increase rightward.
    # highD numbering includes the outside strip above the upper carriageway.
    upper = len(str(info.upperLaneMarkings).split(";"))
    lower = len(str(info.lowerLaneMarkings).split(";"))
    skipped = []
    for vid, g in df.groupby("id", sort=True):
        frame = g.frame.to_numpy() - 1
        if np.any(np.diff(frame) != 1):
            raise ValueError(f"noncontinuous track {rec}/{vid}")
        ticks = np.arange((2 * frame[0] + 4) // 5, 2 * frame[-1] // 5 + 1)
        if not len(ticks):
            continue
        native = 5 * ticks // 2
        idx = native - frame[0]
        dt = (5 * ticks - 2 * native) / 50.0
        arr = g.to_numpy()[idx]
        _, _, x, y, width, height, vx, vy, ax, lane_raw = arr.T
        sign = 1 if meta.at[vid, "drivingDirection"] == 2 else -1
        # Rightward road coordinate and forward road coordinate, feet.
        lateral = sign * (y + height / 2 + vy * dt) / FT
        forward = sign * (x + width / 2 + vx * dt) / FT
        lane = lane_raw - upper - 1 if sign == 1 else upper + 1 - lane_raw
        # A few trajectories enter the median/shoulder (e.g. 26/496).
        # Omit the whole track to avoid joining segments across a missing interval.
        n_lanes = (lower if sign == 1 else upper) - 1
        if lane.min() < 1 or lane.max() > n_lanes:
            skipped.append(int(vid))
            continue
        i = np.arange(len(ticks))
        left, right = np.maximum(0, i - 40), np.minimum(len(i) - 1, i + 40)
        lat = np.where(
            (lane[right] > lane) | (lane > lane[left]),
            3,
            np.where((lane[right] < lane) | (lane < lane[left]), 2, 1),
        )
        left, right = np.maximum(0, i - 30), np.minimum(len(i) - 1, i + 50)
        past = (forward - forward[left]) / np.maximum(1, i - left)
        future = (forward[right] - forward) / np.maximum(1, right - i)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = future / past
        lon = np.where(
            (i == left) | (i == right), 1, np.where(ratio < 0.8, 2, np.where(ratio > 1.25, 3, 1))
        )
        kind = {"Car": 2, "Truck": 3}[meta.at[vid, "class"]]
        a = np.zeros((len(i), 50), np.float32)
        a[:, :11] = np.column_stack(
            np.broadcast_arrays(
                rec, vid, ticks + 1, lateral, forward, sign * vx / FT, sign * ax / FT, lane, kind, lat, lon
            )
        )
        records.append(a)
        lengths.append(len(i))
        dirs.append(sign)
    rows = np.concatenate(records)
    fill_grid(rows, np.lexsort((rows[:, 1], rows[:, 2])), np.repeat(dirs, lengths))
    eligible = np.concatenate([(np.arange(n) >= 30) & (np.arange(n) < n - 50) for n in lengths])
    tmp = shard.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        traj=rows[eligible],
        track=rows[:, 2:11],
        ids=rows[np.cumsum([0] + lengths[:-1]), 1],
        lengths=np.array(lengths),
        excluded_non_driving_lane=np.array(skipped, dtype=int),
    )
    os.replace(tmp, shard)
    print(f"{rec:02d}: {len(lengths)} tracks, {eligible.sum()} eligible anchors", flush=True)


def convert(raw, selections, out):
    out.mkdir(parents=True, exist_ok=True)
    parts = out / "shards"
    parts.mkdir(exist_ok=True)
    recording_sets = {"train": set(range(1, 61)) - TEST - VALIDATION, "val": VALIDATION, "test": TEST}
    identity = {
        "archive_sha256": hash_file(raw),
        "converter_sha256": hash_file(Path(__file__)),
        "recordings": {s: sorted(x) for s, x in recording_sets.items()},
    }
    protocol = out / "conversion_protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Inputs or converter changed: use a separate output directory")
    protocol.write_text(json.dumps(identity, indent=2))
    with ZipFile(raw) as z:
        for split in selections:
            dst = out / FILES[split]
            if dst.exists():
                continue
            paths = []
            for r in sorted(recording_sets[split]):
                p = parts / f"{r:02d}.npz"
                if not p.exists():
                    one_recording(z, r, p)
                paths.append((r, p))
            rows = []
            trajectories = []
            for r, p in paths:
                with np.load(p) as s:
                    rows.append(s["traj"])
                    trajectories.append(
                        (r, s["ids"].astype(int), np.split(s["track"], np.cumsum(s["lengths"])[:-1]))
                    )
            tracks = np.empty((max(r for r, _ in paths), max(v.max() for _, v, _ in trajectories)), object)
            tracks.fill(np.empty((0, 0), np.float32))
            for r, ids, seq in trajectories:
                for v, t in zip(ids, seq):
                    tracks[r - 1, v - 1] = t.T
            allrows = np.concatenate(rows)
            del rows
            tmp = dst.with_suffix(".partial")
            savemat(str(tmp), {"traj": allrows, "tracks": tracks}, appendmat=False, do_compression=False)
            os.replace(tmp, dst)
            print(f"{dst.name}: {len(allrows)} rows, tracks {tracks.shape}", flush=True)


def hash_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--splits", nargs="+", choices=list(FILES), default=["val", "train", "test"])
    a = ap.parse_args()
    convert(a.raw, a.splits, a.out)
