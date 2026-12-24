"""STDAN inference and offline replay inputs."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from loader import Batches, Episodes, FT, anchors, sample
from model import physics, row_features, Refresh2, verify_features
from scheduler import build_table, Table

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "checkpoints"
DATASETS = ("NGSIM", "highD")
BUDGETS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def load_checkpoint(dataset, path=None):
    ck = torch.load(path or WEIGHTS / f"{dataset}.pt", map_location="cpu", weights_only=True)
    if ck["dataset"] != dataset:
        raise ValueError(f"Expected {dataset} weights, got {ck['dataset']}")
    return ck


def slow_model(upstream, weights, device, *, initialize=False):
    """Import the two STDAN modules from the user's own checkout."""
    if not all((upstream / f).is_file() for f in ("model5f_mult.py", "config.py")):
        raise FileNotFoundError(f"STDAN checkout missing at {upstream}. See README.md.")
    sys.path.insert(0, str(upstream.resolve()))
    from config import args
    from model5f_mult import GDEncoder, Generator

    cfg = dict(args, device=torch.device(device), train_flag=True)
    if cfg["use_true_man"] or cfg["use_maneuvers"]:
        raise ValueError("Use the original STDAN single-output configuration.")
    modules = GDEncoder(cfg), Generator(cfg)
    for model, suffix in zip(modules, ("gd", "g")):
        if not initialize:
            model.load_state_dict(weights[f"slow_{suffix}"])
        model.to(device).eval()
    return modules


def forward_slow(pair, batch, device, *, train=False):
    x = pair[0](*(batch[i].to(device) for i in (0, 1, 2, 7, 8, 9, 10, 13, 14)))
    labels = [v.to(device) if train else torch.zeros_like(v, device=device) for v in batch[3:5]]
    return pair[1](x, *labels)


@torch.no_grad()
def predict(pair, batches, rows, device, batch_size=128):
    xy = np.empty((len(rows), 25, 2), np.float32)
    info = np.empty((len(rows), 12), np.float32)
    for i in range(0, len(rows), batch_size):
        sl = slice(i, i + batch_size)
        data = batches.collate_fn(rows[sl])
        pred, lat, lon = forward_slow(pair, data, device)
        params = pred.transpose(0, 1).cpu().numpy()
        xy[sl] = params[:, :, :2]
        inverse_std = np.maximum(np.abs(params[:, [4, 14, 24], 2:4]), 1e-3)
        info[sl, :6] = np.log(FT / inverse_std).reshape(-1, 6)
        info[sl, 6:9], info[sl, 9:] = lat.cpu().numpy(), lon.cpu().numpy()
    if not np.isfinite(xy).all() or not np.isfinite(info).all():
        raise ValueError("Non-finite slow prediction")
    return xy, info


def build(split, ep, slow, info, weights, device):
    """Precompute candidate errors for replay. The scheduler only sees causal inputs."""
    ck = weights["refresh"]
    model = Refresh2(ck["d_in"], ck["hidden"])
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    fp, rf = [], []
    for start in range(0, len(split.hist), 8192):
        h = split.hist[start : start + 8192]
        fp.append(physics(h))
        rf.append(row_features(h))
    fp, rf = np.concatenate(fp), np.concatenate(rf)

    def refresh(c, dst, age, src):
        x, anc = verify_features(split, slow, src, dst, age, c, fp[dst], rf[dst], info[src])
        return model.apply(x, fp[dst], c, anc, dev=device, chunk=4096)

    refresh.needs_src = True
    # Several observers can share a target. Compute its candidate errors just once.
    _, index, inverse = np.unique(ep.target_row, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    blocks = []
    for i in range(0, len(index), 12000):
        sel = index[i : i + 12000]
        part = Episodes(*(v[sel] for v in vars(ep).values()))
        blocks.append(build_table(split, part, fp, slow, refresh))
    table = Table(
        *(np.concatenate([getattr(b, k) for b in blocks])[inverse] for k in Table.__dataclass_fields__)
    )
    table.track = np.unique(
        ep.episode.astype(np.int64) * 100000 + split.traj[ep.target_row, 1].astype(np.int64),
        return_inverse=True,
    )[1]
    table.weight, table.episode, table.step = ep.weight, ep.episode, ep.step
    return SimpleNamespace(ep=ep, table=table, rf=rf)


def prepare(dataset, data, upstream, weights, device, n, part="test"):
    name = (
        "TestSet"
        if part == "test"
        else ("TrainSet" if part == "train" and dataset == "highD" else "ValSet")
    )
    path = data / dataset / (name + ".mat")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See README.md.")
    print(f"Sampling {dataset} {name} ({part}) ...", flush=True)
    pair = slow_model(upstream, weights, device)
    batches = Batches(path)
    ep, rows = sample(batches, n, part)
    split = anchors(batches, rows)
    print(
        f"{len(np.unique(ep.episode))} nonempty episodes, {len(ep.step)} target steps, "
        f"{len(rows)} distinct anchors",
        flush=True,
    )
    slow, info = predict(pair, batches, rows, device)
    del batches, pair
    return build(split, ep, slow, info, weights, device)
