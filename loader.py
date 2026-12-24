"""STDAN input batches and observer-centred episodes at 5 Hz."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from scipy.io import loadmat

FT = 0.3048
HIST = 16  # 3 s at 5 Hz including current
FUT = 25  # 5 s at 5 Hz


@dataclass
class Split:
    traj: np.ndarray  # (N, 50) or compact identifiers (N, 3) after sampling
    hist: np.ndarray  # (N, HIST, 2) relative to current, feet, NaN where missing
    fut: np.ndarray  # (N, FUT, 2) relative to current, feet
    pos: np.ndarray  # (N, 2) absolute current position, feet
    vel: np.ndarray  # (N,) recorded speed, ft/s
    key_to_row: dict  # (ds, veh, frame) -> row


class Batches:
    def __init__(self, mat_file, t_h=30, t_f=50, d_s=2, enc_size=64, grid_size=(13, 3)):
        if (t_h, t_f, d_s, grid_size) != (30, 50, 2, (13, 3)):
            raise ValueError("Expected the published STDAN data protocol")
        m = loadmat(mat_file)
        self.D = np.ascontiguousarray(m.pop("traj"), dtype=np.float32)
        tracks = m.pop("tracks")
        self.enc_size = enc_size
        self.first = np.zeros(np.add(tracks.shape, 1), dtype=np.int32)
        self.size = np.zeros_like(self.first)
        self.start = np.zeros_like(self.first)
        pieces = []
        offset = 0
        for (r, v), tr in np.ndenumerate(tracks):
            if not tr.size:
                continue
            if tr.shape[0] != 9 or not np.all(np.diff(tr[0]) == 1):
                raise ValueError(f"Non-consecutive track {(r+1,v+1)}")
            pieces.append(tr.T)
            self.first[r + 1, v + 1] = int(tr[0, 0])
            self.size[r + 1, v + 1] = tr.shape[1]
            self.start[r + 1, v + 1] = offset
            offset += tr.shape[1]
        self.tracks = np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)

    def __len__(self):
        return len(self.D)

    def __getitem__(self, idx):
        return idx

    def collate_fn(self, indices):
        rows = self.D[indices]
        r, v, t = rows[:, :3].astype(np.int32).T
        offsets = t - self.first[r, v]
        if np.any(offsets < 30) or np.any(offsets + 50 >= self.size[r, v]):
            raise ValueError("Invalid target anchor")
        now = self.start[r, v] + offsets
        past = np.arange(-30, 1, 2)
        ego = self.tracks[now[:, None] + past]
        origin = ego[:, -1:, 1:3]
        hist = ego[:, :, 1:3] - origin
        fut = self.tracks[now[:, None] + np.arange(2, 51, 2), 1:3] - origin
        ids = rows[:, 11:].astype(np.int32)
        off = t[:, None] - self.first[r[:, None], ids]
        ok = (ids > 0) & (off >= 30) & (off < self.size[r[:, None], ids])
        parent, slot = np.nonzero(ok)
        nnow = self.start[r[parent], ids[parent, slot]] + off[parent, slot]
        near = self.tracks[nnow[:, None] + past]
        nh = near[:, :, 1:3] - origin[parent]
        dist = np.sqrt(np.square(hist[parent] - nh).sum(axis=2, keepdims=True))
        mask = np.broadcast_to(ok.reshape(-1, 3, 13, 1), (len(r), 3, 13, self.enc_size)).copy()
        eye = np.eye(3, dtype=np.float32)

        def series(a):
            return torch.from_numpy(np.ascontiguousarray(a.swapaxes(0, 1)))

        return (
            series(hist),
            series(nh),
            torch.from_numpy(mask),
            torch.from_numpy(eye[rows[:, 9].astype(int) - 1]),
            torch.from_numpy(eye[rows[:, 10].astype(int) - 1]),
            series(fut),
            series(np.ones_like(fut)),
            series(ego[:, :, 3:5]),
            series(near[:, :, 3:5]),
            series(ego[:, :, 5:6]),
            series(near[:, :, 5:6]),
            series(np.zeros_like(hist[:, :, :1])),
            series(dist),
            series(ego[:, :, 6:7]),
            series(near[:, :, 6:7]),
            torch.from_numpy(np.column_stack((slot // 13, slot % 13)).astype(np.float32)),
        )


LANE_FACTOR = {0: 1.0, -1: 0.5, 1: 0.5}


@dataclass
class Episodes:
    target_row: np.ndarray  # (M,) row in split of each target-step
    episode: np.ndarray  # (M,) episode id
    step: np.ndarray  # (M,) step within episode
    weight: np.ndarray  # (M,) risk weight
    rel: np.ndarray  # (M, 4) gap_m, lane offset, closing speed m/s, ttc s (inf if none)
    prev_row: np.ndarray  # (M, K) row of the same target k steps earlier (-1 if absent)


def build_episodes(
    split: Split,
    n_episodes: int,
    length: int = 50,
    max_age: int = 10,
    seed: int = 0,
    exclude_observers=None,
) -> Episodes:
    rng = np.random.default_rng(seed)
    traj = split.traj
    ds, veh, frame = traj[:, 0].astype(int), traj[:, 1].astype(int), traj[:, 2].astype(int)
    k2r = split.key_to_row
    # candidate observer start rows: need `length` consecutive 5 Hz rows of the same vehicle
    starts = []
    for i in rng.permutation(len(traj)):
        last = (ds[i], veh[i], frame[i] + 2 * (length - 1))
        if last in k2r and (exclude_observers is None or (ds[i], veh[i]) not in exclude_observers):
            starts.append(i)
            if len(starts) == n_episodes:
                break
    rows, eps, steps, ws, rels = [], [], [], [], []
    for e, i in enumerate(starts):
        for t in range(length):
            o = k2r[(ds[i], veh[i], frame[i] + 2 * t)]
            grid = traj[o, 11:].astype(int)
            o_lane = traj[o, 7]
            for cell, nid in enumerate(grid):
                if nid <= 0:
                    continue
                r = k2r.get((ds[i], nid, frame[o]))
                if r is None:
                    continue
                gap = (split.pos[r, 1] - split.pos[o, 1]) * FT
                dl = int(np.sign(traj[r, 7] - o_lane))
                closing = (
                    (split.vel[o] - split.vel[r]) * FT if gap > 0 else (split.vel[r] - split.vel[o]) * FT
                )
                ttc = abs(gap) / closing if closing > 0.1 else np.inf
                urgency = 1.0 if ttc <= 2.0 else 2.0 / ttc
                w = np.exp(-abs(gap) / 30.0) * LANE_FACTOR.get(dl, 0.5) + urgency
                rows.append(r)
                eps.append(e)
                steps.append(t)
                ws.append(w)
                rels.append((gap, dl, closing, ttc))
    target_row = np.asarray(rows)
    prev = np.full((len(target_row), max_age), -1, np.int64)
    for j, r in enumerate(target_row):
        for k in range(1, max_age + 1):
            prev[j, k - 1] = k2r.get((ds[r], veh[r], frame[r] - 2 * k), -1)
    return Episodes(
        target_row,
        np.asarray(eps),
        np.asarray(steps),
        np.asarray(ws, np.float32),
        np.asarray(rels, np.float32),
        prev,
    )


def shift_cached(
    split: Split, pred: np.ndarray, src_row: np.ndarray, dst_row: np.ndarray, age: np.ndarray
) -> np.ndarray:
    """Reuse a slow prediction made `age` steps earlier at the current time.

    pred: (N_rows, 25, 2) predictions of the split (relative to their own origin).
    Returns (len(dst_row), 25, 2) relative to the current position; horizon beyond the
    cached prediction is extrapolated with its final velocity.
    """
    p = pred[src_row].astype(np.float64)  # (M,25,2)
    absolute = p + split.pos[src_row][:, None, :]
    last_v = absolute[:, -1] - absolute[:, -2]
    out = np.empty_like(p)
    idx = age[:, None] + np.arange(25)[None, :]  # new step j (time t+0.2(j+1)) = old index age+j
    for j in range(25):
        k = idx[:, j]
        inside = k < 25
        out[inside, j] = absolute[inside, k[inside]]
        over = ~inside
        out[over, j] = absolute[over, 24] + last_v[over] * (k[over] - 24)[:, None]
    return (out - split.pos[dst_row][:, None, :]).astype(np.float32)


def observers_of(split: Split, n_episodes: int, length: int = 50, seed: int = 0) -> set:
    """Return the recording and vehicle IDs selected by build_episodes for this seed."""
    traj = split.traj
    ds, veh, frame = traj[:, 0].astype(int), traj[:, 1].astype(int), traj[:, 2].astype(int)
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(len(traj)):
        if (ds[i], veh[i], frame[i] + 2 * (length - 1)) in split.key_to_row:
            out.append((ds[i], veh[i]))
            if len(out) == n_episodes:
                break
    return set(out)


def anchors(batches, rows):
    d = batches.D[rows]
    ds, v, t = d[:, :3].astype(np.int64).T
    offset = t - batches.first[ds, v]
    if np.any(offset < 30) or np.any(offset + 50 >= batches.size[ds, v]):
        raise ValueError("The MAT split must provide 3 s of history and 5 s of future per target.")
    now = batches.start[ds, v] + offset
    pos = batches.tracks[now, 1:3]
    hist = batches.tracks[now[:, None] + np.arange(-30, 1, 2), 1:3] - pos[:, None]
    fut = batches.tracks[now[:, None] + np.arange(2, 51, 2), 1:3] - pos[:, None]
    return Split(d[:, :3], hist, fut, pos, batches.tracks[now, 3], {})


def sample(batches, n, part):
    d = batches.D
    ds, v, t = d[:, :3].astype(np.int32).T
    now = batches.start[ds, v] + t - batches.first[ds, v]
    keys = {tuple(map(int, row)): i for i, row in enumerate(d[:, :3])}
    base = SimpleNamespace(
        traj=d, pos=batches.tracks[now, 1:3], vel=batches.tracks[now, 3], key_to_row=keys
    )
    if part == "test":
        exclude = observers_of(base, n, seed=7)
        ep = build_episodes(base, n, seed=8, exclude_observers=exclude)
    else:
        ep = build_episodes(base, n, seed=1)
        keep = (ep.episode % 5 == 0) if part == "val" else (ep.episode % 5 != 0)
        ep = Episodes(*(v[keep] for v in vars(ep).values()))
    if len(ep.step) == 0:
        raise ValueError("No eligible targets. Increase --episodes and check the data split.")
    rows = np.unique(np.r_[ep.target_row, ep.prev_row.ravel()])
    rows = rows[rows >= 0]
    ep.target_row = np.searchsorted(rows, ep.target_row)
    ep.prev_row = np.where(ep.prev_row < 0, -1, np.searchsorted(rows, ep.prev_row))
    return ep, rows
