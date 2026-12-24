"""Train the scheduler or repeat all three stages with the fixed reuse teacher."""

import argparse
import copy
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from loader import Batches, anchors, shift_cached
from model import (
    L,
    ROW_DIM,
    Refresh,
    Refresh2,
    VoPFormer,
    physics,
    reuse_loss,
    row_features,
    step_features,
    verify_features,
)
from pipeline import DATASETS, ROOT, forward_slow, load_checkpoint, predict, prepare, slow_model
from scheduler import (
    LearnedPolicy,
    PeriodicPolicy,
    RandomPolicy,
    Table,
    ValueCostPolicy,
    cat_runs,
    record_runs,
    target_sequences,
)


def objective(pair, batch, device, teacher, rng, mse=False, extra=False):
    pred, lat, lon = forward_slow(pair, batch, device, train=True)
    future = batch[5].to(device)
    delta = future - pred[..., :2]
    if mse:
        trajectory = delta.square().sum(-1).mean()
    else:
        # STDAN parameterizes the Gaussian with inverse standard deviations.
        inv = pred[..., 2:4]
        corr = pred[..., 4]
        det = 1 - corr.square()
        x, y = (delta * inv).unbind(-1)
        q = (x.square() + y.square() - 2 * corr * x * y) / (2 * det)
        trajectory = (q + 0.5 * det.log() - inv.log().sum(-1) + 1.8379).mean()
    loss = trajectory
    for prob, truth in zip((lat, lon), batch[3:5]):
        loss = loss - (prob * truth.to(device)).sum(-1).log().mean()
    if teacher is not None:
        loss = loss + reuse_loss(
            pred[..., :2].transpose(0, 1),
            future.transpose(0, 1),
            batch[0].transpose(0, 1).numpy(),
            teacher,
            rng,
        )
    if extra:
        loss = loss + 2 * (delta * 0.3048).square().sum(-1).mean()
    return loss


def optimize(pair, ds, device, phase, teacher=None, *, epochs=3, limit=None):
    extra = phase == "continuation"
    lr = {"base": 0.0005, "reuse": 0.00005, "continuation": 0.000012}[phase]
    rng = np.random.default_rng(8642 if extra else 0)
    optimizers = [torch.optim.Adam(net.parameters(), lr=lr) for net in pair]
    schedules = [torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.6) for opt in optimizers]
    averaged = copy.deepcopy(pair) if extra else None
    for net in pair:
        net.train()
    for epoch in range(epochs):
        if extra:
            order = rng.permutation(len(ds))[: 2048 * 128]
        elif phase == "reuse":
            order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(epoch)).numpy()
        else:
            order = torch.randperm(len(ds)).numpy()
        if limit is not None:
            order = order[: 128 * limit]
        for i in range(0, len(order), 128):
            batch = ds.collate_fn(order[i : i + 128])
            for opt in optimizers:
                opt.zero_grad()
            loss = objective(pair, batch, device, teacher, rng, phase == "base" and epoch < 6, extra)
            loss.backward()
            for net, opt in zip(pair, optimizers):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
                opt.step()
            if extra:
                with torch.no_grad():
                    for ema, net in zip(averaged, pair):
                        for avg, param in zip(ema.parameters(), net.parameters()):
                            avg.lerp_(param, 0.01)
            if i % (128 * 500) == 0:
                print(phase, epoch + 1, i // 128, float(loss.detach()), flush=True)
        for sched in schedules:
            sched.step()
    return averaged if extra else pair


def fit_slow(a, weights):
    ds = Batches(a.data / a.dataset / "TrainSet.mat")
    pair = slow_model(a.stdan, None, a.device, initialize=True)
    state = weights["reuse_teacher"]
    teacher = Refresh(state["mu"].numel())
    teacher.load_state_dict(state)
    teacher.to(a.device).eval().requires_grad_(False)
    limit = 1 if a.smoke else None
    optimize(pair, ds, a.device, "base", epochs=1 if a.smoke else 20, limit=limit)
    optimize(pair, ds, a.device, "reuse", teacher, epochs=1 if a.smoke else 3, limit=limit)
    if a.dataset == "highD":
        pair = optimize(pair, ds, a.device, "continuation", teacher, epochs=1, limit=limit)
    for net, key in zip(pair, ("slow_gd", "slow_g")):
        weights[key] = net.cpu().state_dict()


def pairs(ds, model, size, seed, device, highd):
    rng = np.random.default_rng(seed)
    d = ds.D
    dst = rng.integers(0, len(d), size=int(size * 1.3))
    age = rng.integers(1, 11, size=len(dst))
    if highd:
        src = dst - 2 * age
        ok = (src >= 0) & (d[src.clip(min=0), :2] == d[dst, :2]).all(1)
    else:
        keys = {tuple(map(int, row)): i for i, row in enumerate(d[:, :3])}
        src = np.array(
            [keys.get((int(r), int(v), int(t) - 2 * a), -1) for (r, v, t), a in zip(d[dst, :3], age)]
        )
        ok = src >= 0
    dst, src, age = [a[ok][:size] for a in (dst, src, age)]
    if not len(dst) or not np.all(d[dst, 2] - d[src, 2] == 2 * age):
        raise ValueError("Check timestamps and vehicle ordering in the split.")
    unique, idx = np.unique(src, return_inverse=True)
    xy, si = predict(model, ds, unique, device)
    bank = [np.empty((len(dst), *shape), np.float32) for shape in [(39,), *((25, 2),) * 4]]
    for i in range(0, len(dst), 8192):
        sl = slice(i, i + 8192)
        n = len(dst[sl])
        a = np.arange(n)
        b = a + n
        subset = anchors(ds, np.r_[dst[sl], src[sl]])
        slow = np.zeros((2 * n, 25, 2), np.float32)
        slow[b] = xy[idx[sl]]
        cp = shift_cached(subset, slow, b, a, age[sl])
        fp = physics(subset.hist[a])
        x, anc = verify_features(
            subset, slow, b, a, age[sl], cp, fp, row_features(subset.hist[a]), si[idx[sl]]
        )
        for tensor, values in zip(bank, (x, fp, cp, anc, subset.fut[a])):
            tensor[sl] = values
    return [torch.from_numpy(a) for a in bank], d[dst, 1].astype(int)


def train_refresh(train_data, val_data, device, epochs):
    torch.manual_seed(0)
    model = Refresh2(39)
    model.mu.copy_(train_data[0].mean(0))
    model.sd.copy_(train_data[0].std(0) + 0.001)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = np.inf, None
    rng = np.random.default_rng(0)
    ids = np.arange(len(train_data[0]))
    for epoch in range(epochs):
        rng.shuffle(ids)
        model.train()
        for i in range(0, len(ids), 4096):
            x, fp, cp, anc, truth = [v[ids[i : i + 4096]].to(device) for v in train_data]
            pred = model(x, fp, cp, anc)[0]
            loss = ((pred - truth).square().sum(-1) + 1e-6).sqrt().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        model.eval()
        errors = []
        with torch.no_grad():
            for i in range(0, len(val_data[0]), 8192):
                x, fp, cp, anc, truth = [v[i : i + 8192].to(device) for v in val_data]
                pred = model(x, fp, cp, anc)[0]
                errors.append(torch.linalg.vector_norm(pred - truth, dim=-1).mean(1).cpu())
        ade = float(torch.cat(errors).mean()) * 0.3048
        print(f"Epoch {epoch + 1} | validation ADE {ade:.5f} m")
        if ade < best:
            best = ade
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if state is None:
        raise ValueError("No finite validation score.")
    return {"state": state, "d_in": 39, "hidden": 128}


def fit_refresh(a, weights):
    model = slow_model(a.stdan, weights, a.device)
    data = a.data / a.dataset
    n = 1024 if a.smoke else 1_500_000
    if a.dataset == "highD":
        tr, _ = pairs(Batches(data / "TrainSet.mat"), model, n, 0, a.device, True)
        va, _ = pairs(Batches(data / "ValSet.mat"), model, n // 10, 17, a.device, True)
    else:
        bank, vehicle = pairs(Batches(data / "ValSet.mat"), model, n, 0, a.device, False)
        tr, va = ([x[vehicle % 2 == r] for x in bank] for r in (0, 1))
        del bank
    weights["refresh"] = train_refresh(tr, va, a.device, 1 if a.smoke else 15)


MAXN = 16  # training layout only


# ------------------------------------------------------------------ data
@dataclass
class FrameData:
    seq: np.ndarray  # (Fr, MAXN, L, ROW_DIM) float16
    seq_mask: np.ndarray  # (Fr, MAXN, L) bool (True = valid)
    tmask: np.ndarray  # (Fr, MAXN) bool valid target
    rel: np.ndarray  # (Fr, MAXN, 4)
    weight: np.ndarray  # (Fr, MAXN)
    e_slow: np.ndarray  # (Fr, MAXN)   ADE metres
    e_fast: np.ndarray
    e_cache: np.ndarray  # (Fr, MAXN, K) NaN unavailable
    dis: np.ndarray  # (Fr, MAXN, K)
    rows: np.ndarray  # (Fr, MAXN) table index or -1
    fut_rows: np.ndarray  # (Fr, MAXN, H) table index of the same target h steps later, or -1


H = 10  # lookahead steps (2 s)
GAMMA = 0.9


def row_arrays(table: Table) -> dict:
    return {"e_fast": table.err_fast[:, 0], "e_cache": table.err_cache[:, :, 0], "weight": table.weight}


def frames(table: Table, ep, row_feat: np.ndarray) -> FrameData:
    seq_all, ok_all = target_sequences(row_feat, ep.target_row, ep.prev_row)
    key = table.episode.astype(np.int64) * 1000 + table.step
    order = np.argsort(key, kind="stable")
    k = key[order]
    b = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(k)]
    Fr, K = len(b) - 1, table.err_cache.shape[1]
    fd = FrameData(
        np.zeros((Fr, MAXN, L, ROW_DIM), np.float16),
        np.zeros((Fr, MAXN, L), bool),
        np.zeros((Fr, MAXN), bool),
        np.zeros((Fr, MAXN, 4), np.float32),
        np.zeros((Fr, MAXN), np.float32),
        np.zeros((Fr, MAXN), np.float32),
        np.zeros((Fr, MAXN), np.float32),
        np.full((Fr, MAXN, K), np.nan, np.float32),
        np.full((Fr, MAXN, K), np.nan, np.float32),
        np.full((Fr, MAXN), -1, np.int64),
        np.full((Fr, MAXN, H), -1, np.int64),
    )
    tkey = table.track.astype(np.int64) * 1000 + table.step
    lookup = dict(zip(tkey.tolist(), range(len(tkey))))
    for f in range(Fr):
        idx = order[b[f] : b[f + 1]][:MAXN]
        n = len(idx)
        fd.seq[f, :n] = seq_all[idx]
        fd.seq_mask[f, :n] = ok_all[idx]
        fd.tmask[f, :n] = True
        fd.rel[f, :n] = ep.rel[idx]
        fd.weight[f, :n] = table.weight[idx]
        fd.e_slow[f, :n] = table.err_slow[idx, 0]
        fd.e_fast[f, :n] = table.err_fast[idx, 0]
        fd.e_cache[f, :n] = table.err_cache[idx, :, 0]
        fd.dis[f, :n] = table.dis_cache[idx]
        fd.rows[f, :n] = idx
        for h in range(1, H + 1):
            fd.fut_rows[f, :n, h - 1] = [lookup.get(int(x) + h, -1) for x in tkey[idx]]
    return fd


RHOS_TRAIN = (0.05, 0.1, 0.2, 0.3, 0.5)


def _batch(fd: FrameData, ids, dev, K, glob, roll, rids):
    """Match each frame with its rollout history and discounted reuse gains."""
    seq = torch.from_numpy(fd.seq[ids].astype(np.float32)).to(dev)
    sm = torch.from_numpy(fd.seq_mask[ids]).to(dev)
    tm = torch.from_numpy(fd.tmask[ids]).to(dev)
    n = fd.tmask[ids].sum(1, keepdims=True).repeat(MAXN, 1)
    age = roll["age"][rids, ids].astype(np.int64)
    nxt = roll["nxt"][rids, ids].astype(np.int64)
    rho = roll["rho"][rids]
    ai = np.clip(age - 1, 0, K - 1)
    ec = np.take_along_axis(fd.e_cache[ids], ai[..., None], 2)[..., 0]
    ds = np.take_along_axis(fd.dis[ids], ai[..., None], 2)[..., 0]
    unavailable = (age > K) | np.isnan(ec)
    age = np.where(unavailable, K + 1, age)
    ec = np.where(unavailable, np.nan, ec)
    stepf = step_features(
        fd.rel[ids].reshape(-1, 4),
        fd.weight[ids].reshape(-1),
        age.reshape(-1),
        ds.reshape(-1),
        n.reshape(-1),
        K,
        np.repeat(rho, MAXN),
    ).reshape(len(ids), MAXN, -1)
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(dev)
    # lookahead value of calling now: immediate gain + discounted gain from a fresher cache,
    # counted only until the track's next real call (after which both branches coincide)
    ef_now = fd.e_fast[ids]
    nc0 = np.where(
        unavailable,
        ef_now,
        np.nan_to_num(ec),
    )
    value = fd.weight[ids] * (nc0 - fd.e_slow[ids])
    if glob is not None:

        def nocall(j, a):
            ok = (j >= 0) & (a <= K)
            jj, aa = np.maximum(j, 0), np.clip(a - 1, 0, K - 1)
            c = glob["e_cache"][jj, aa]
            f = glob["e_fast"][jj]
            return np.where(ok & ~np.isnan(c), c, f)

        for h in range(1, H + 1):
            j = fd.fut_rows[ids, :, h - 1]
            ok = (j >= 0) & (h < nxt)
            jj = np.maximum(j, 0)
            no = nocall(j, np.where(unavailable, K + 1, age + h))
            yes = nocall(j, np.full(j.shape, h))
            value = value + np.where(ok, GAMMA**h * glob["weight"][jj] * (no - yes), 0.0)
    return (
        seq,
        sm,
        t(stepf),
        tm,
        t(fd.e_slow[ids]),
        t(fd.e_fast[ids]),
        t(np.nan_to_num(ec, nan=1e3)),
        torch.from_numpy(~unavailable).to(dev),
        t(np.nan_to_num(value)),
    )


def _loss(model, b, rank_w):
    seq, sm, stepf, tm, es, ef, ec, cok, value = b
    out, logvar = model(seq, sm, stepf, tm)
    tgt = torch.log(torch.stack([es, ef, ec], -1) + 0.1)
    valid = torch.stack([tm, tm, tm & cok], -1)
    nll = 0.5 * ((out[..., :3] - tgt) ** 2 * torch.exp(-logvar[..., :3]) + logvar[..., :3])
    reg = torch.where(valid, nll, torch.zeros_like(nll)).sum() / valid.sum()
    # value head: lookahead value of a call (Gaussian NLL)
    mv, lvv = out[..., 3], logvar[..., 3]
    nllv = 0.5 * ((mv - value) ** 2 * torch.exp(-lvv) + lvv)
    reg = reg + torch.where(tm, nllv, torch.zeros_like(nllv)).sum() / tm.sum()
    # listwise ranking of the true value within each frame
    ben = value
    pben = mv
    neg = torch.finfo(pben.dtype).min / 4
    lp = F.log_softmax(torch.where(tm, pben, neg), 1)
    q = F.softmax(torch.where(tm, ben / 0.5, neg), 1)
    rank = -torch.where(tm, q * lp, torch.zeros_like(lp)).sum(1).mean()
    return reg + rank_w * rank


def train(
    model,
    fd_tr: FrameData,
    fd_va: FrameData,
    K=10,
    epochs=15,
    bs=256,
    lr=2e-3,
    rank_w=1.0,
    dev="cuda",
    seed=0,
    log=print,
    glob_tr=None,
    glob_va=None,
    roll_tr=None,
    roll_va=None,
):
    """roll_tr / roll_va: recorded runs {"age","nxt": (R, Fr, MAXN), "rho": (R,)} on fd_tr / fd_va."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(fd_tr.seq) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    best, best_state = 1e9, None
    vr = np.random.default_rng(7).integers(0, len(roll_va["rho"]), len(fd_va.seq))
    for ep_i in range(epochs):
        model.train()
        perm = rng.permutation(len(fd_tr.seq))
        tot = 0
        rr = rng.integers(0, len(roll_tr["rho"]), len(perm))
        for s in range(0, len(perm), bs):
            b = _batch(fd_tr, perm[s : s + bs], dev, K, glob_tr, roll_tr, rr[s : s + bs])
            loss = _loss(model, b, rank_w)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(perm[s : s + bs])
        model.eval()
        vl = 0
        with torch.no_grad():
            for s in range(0, len(fd_va.seq), 1024):
                ids = np.arange(s, min(s + 1024, len(fd_va.seq)))
                vb = _batch(fd_va, ids, dev, K, glob_va, roll_va, vr[ids])
                vl += _loss(model, vb, rank_w).item() * len(ids)
        vl /= len(fd_va.seq)
        log(f"[VoPT] epoch {ep_i+1}/{epochs} train {tot/len(perm):.4f} val {vl:.4f}")
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def fit_policy(scenes, weights, device, epochs, seeds):
    for scene in scenes:
        scene.frames = frames(scene.table, scene.ep, scene.rf)
        scene.glob = row_arrays(scene.table)
        scene.runs = None
    tr, val = scenes

    def train_model(net, seed):
        return train(
            net,
            tr.frames,
            val.frames,
            dev=device,
            seed=seed,
            epochs=epochs,
            glob_tr=tr.glob,
            glob_va=val.glob,
            roll_tr=tr.runs,
            roll_va=val.runs,
        )

    prev = None
    for rnd in range(3):
        for scene in scenes:
            policies = (
                [PeriodicPolicy(), RandomPolicy(), ValueCostPolicy()]
                if prev is None
                else [LearnedPolicy(prev, scene.rf, scene.ep, lam=0.0, dev=device)]
            )
            runs = record_runs(scene.table, scene.frames, [(p, r) for p in policies for r in RHOS_TRAIN])
            scene.runs = cat_runs(scene.runs, runs)
        print(f"Round {rnd} | {len(tr.runs['rho'])} rollouts per split", flush=True)
        if rnd < 2:
            torch.manual_seed(0)
            prev = train_model(VoPFormer(), 0)
    for seed in seeds:
        torch.manual_seed(seed)
        net = train_model(VoPFormer(d=48, t_layers=1), seed)
        weights[f"vopt_seed{seed}"] = net.cpu().state_dict()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--stdan", type=Path, default=ROOT / "external/stdan")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--device", default="cuda")
    p.add_argument("--full", action="store_true", help="Train STDAN and the refresher before VoP-Former")
    p.add_argument("--episodes", type=int, default=2500, help="Draws before the development split")
    p.add_argument("--epochs", type=int, default=15, help="Scheduler epochs per round")
    p.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    p.add_argument("--smoke", action="store_true", help="Use a small sample and one epoch for testing")
    a = p.parse_args()
    if a.episodes < 5 or a.epochs < 1:
        p.error("Use at least five episodes and one epoch.")
    if a.smoke:
        a.episodes, a.epochs, a.seeds = min(a.episodes, 20), 1, [0]
    a.out.mkdir(parents=True, exist_ok=False)
    keys = ["dataset", "reuse_teacher"]
    if not a.full:
        keys += ["slow_gd", "slow_g", "refresh"]
    weights = {k: v for k, v in load_checkpoint(a.dataset).items() if k in keys}
    if a.full:
        fit_slow(a, weights)
        fit_refresh(a, weights)
    scenes = [
        prepare(a.dataset, a.data, a.stdan, weights, a.device, a.episodes, part)
        for part in ("train", "val")
    ]
    fit_policy(scenes, weights, a.device, a.epochs, a.seeds)
    path = a.out / f"{a.dataset}.pt"
    torch.save(weights, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
