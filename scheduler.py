"""Per-frame budgeted scheduling simulator.

At every step of an observer episode the scheduler may call the slow predictor for at
most floor(credit + rho * n_targets) targets, capped by the frame size. Unspent
credit carries to the next frame of that episode. Every other target gets
either its cached slow prediction (shifted to the current time) or the fast prediction.

All errors are precomputed: for every target-step we know the error of FAST, SLOW and
CACHE(age=1..K). A policy only sees causal features, never these errors (except Oracle).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from loader import FT, Split, Episodes, shift_cached
from model import L, step_features, K

HORIZONS = (4, 9, 14, 19, 24)  # 1..5 s indices


def _err_stats(pred: np.ndarray, fut: np.ndarray) -> np.ndarray:
    """(M, 6): ADE, e1..e5 (metres)."""
    e = np.linalg.norm(pred - fut, axis=-1) * FT
    return np.concatenate([e.mean(1, keepdims=True), e[:, HORIZONS]], 1).astype(np.float32)


@dataclass
class Table:
    err_fast: np.ndarray  # (M,6)
    err_slow: np.ndarray  # (M,6)
    err_cache: np.ndarray  # (M,K,6), NaN where unavailable
    dis_cache: (
        np.ndarray
    )  # (M,K) fast-vs-cached-slow disagreement (m, mean over horizon), NaN if unavailable
    dis_slow_fast: np.ndarray  # (M,) |slow - fast| (needs slow call; for labels/analysis only)
    track: np.ndarray  # (M,) id of (episode, target vehicle)
    step: np.ndarray  # (M,)
    weight: np.ndarray  # (M,)
    episode: np.ndarray  # (M,)


def build_table(
    split: Split, ep: Episodes, fast_pred: np.ndarray, slow_pred: np.ndarray, refresh=None
) -> Table:
    """refresh: optional callable (cache_pred, dst_rows, age) -> refreshed cache prediction
    (intent-cached kinematic refresh); every no-call reuse then goes through it."""
    r = ep.target_row
    fut = split.fut[r]
    K = ep.prev_row.shape[1]
    err_fast = _err_stats(fast_pred[r], fut)
    err_slow = _err_stats(slow_pred[r], fut)
    err_cache = np.full((len(r), K, 6), np.nan, np.float32)
    dis_cache = np.full((len(r), K), np.nan, np.float32)
    for k in range(1, K + 1):
        src = ep.prev_row[:, k - 1]
        ok = (src >= 0) & ~np.isnan(slow_pred[np.maximum(src, 0), 0, 0])
        if ok.any():
            c = shift_cached(split, slow_pred, src[ok], r[ok], np.full(ok.sum(), k))
            if refresh is not None:
                if getattr(refresh, "needs_src", False):
                    c = refresh(c, r[ok], np.full(ok.sum(), k), src=src[ok])
                else:
                    c = refresh(c, r[ok], np.full(ok.sum(), k))
            err_cache[ok, k - 1] = _err_stats(c, fut[ok])
            dis_cache[ok, k - 1] = np.linalg.norm(c - fast_pred[r[ok]], axis=-1).mean(1) * FT
    dis_sf = np.linalg.norm(slow_pred[r] - fast_pred[r], axis=-1).mean(1) * FT
    veh = split.traj[r, 1].astype(np.int64)
    track = np.unique(ep.episode.astype(np.int64) * 100000 + veh, return_inverse=True)[1]
    return Table(
        err_fast,
        err_slow,
        err_cache,
        dis_cache,
        dis_sf.astype(np.float32),
        track,
        ep.step,
        ep.weight,
        ep.episode,
    )


class Policy:
    """score(): higher = call slow first. fallback(): True = use cache, False = fast."""

    name = "policy"
    max_cache_age = 10
    min_score = -np.inf  # batched simulator: never call a target whose score is not above this

    def reset(self, table: Table, rng: np.random.Generator):
        pass

    def score(self, idx: np.ndarray, age: np.ndarray, table: Table) -> np.ndarray:
        raise NotImplementedError

    def fallback(self, idx: np.ndarray, age: np.ndarray, table: Table) -> np.ndarray:
        return age <= self.max_cache_age

    def score_batch(self, J, age, valid, table, rho):
        s = np.full(J.shape, -np.inf)
        fb = np.zeros(J.shape, bool)
        if valid.any():
            s[valid] = self.score(J[valid], age[valid], table)
            fb[valid] = self.fallback(J[valid], age[valid], table)
        return s, fb


def metrics(table: Table, chosen: np.ndarray, action: np.ndarray) -> dict:
    out = {"call_ratio": float((action == 2).mean()), "cache_ratio": float((action == 1).mean())}
    for wname, w in (("", np.ones(len(chosen))), ("w_", table.weight)):
        w = w / w.sum()
        out[wname + "ADE"] = float((chosen[:, 0] * w).sum())
        for i, s in enumerate(range(1, 6)):
            out[f"{wname}RMSE{s}s"] = float(np.sqrt((chosen[:, i + 1] ** 2 * w).sum()))
        out[wname + "FDE"] = float((chosen[:, 5] * w).sum())
    return out


# ---------------------------------------------------------------- heuristic baselines
class RandomPolicy(Policy):
    name = "Random"

    def reset(self, table, rng):
        self.rng = rng

    def score(self, idx, age, table):
        return self.rng.random(len(idx))


class PeriodicPolicy(Policy):
    """AsyncDriver-style asynchronous refresh: the stalest cache is refreshed first."""

    name = "Periodic (AsyncDriver)"

    def score(self, idx, age, table):
        return age.astype(np.float64) + 1e-3 * np.random.default_rng(0).random(len(idx))


class ValueCostPolicy(Policy):
    """Sripathy 2021: call when the estimated task value of the better model exceeds its cost.

    Value estimate = risk weight x disagreement between the fast prediction and the latest
    (shifted) slow prediction; with no cache the disagreement is unknown and set high.
    """

    name = "Value-Cost (Sripathy)"

    def __init__(self, unknown=5.0):
        self.unknown = unknown

    def score(self, idx, age, table):
        K = table.dis_cache.shape[1]
        ok = age <= K
        d = np.full(len(idx), self.unknown)
        d[ok] = table.dis_cache[idx[ok], age[ok] - 1]
        d = np.nan_to_num(d, nan=self.unknown)
        return table.weight[idx] * d


# ---------------------------------------------------------------- batched simulator
def _layout(table: Table, rows: np.ndarray | None = None):
    """Padded frame layout: (frames, NMAX) table indices (-1 pad), frame episode and step."""
    sel = np.arange(len(table.step)) if rows is None else np.asarray(rows)
    key = table.episode[sel].astype(np.int64) * 1000 + table.step[sel]
    o = sel[np.argsort(key, kind="stable")]
    k = table.episode[o].astype(np.int64) * 1000 + table.step[o]
    b = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(o)]
    sizes = np.diff(b)
    F, N = len(sizes), int(sizes.max())
    pos = np.arange(len(o)) - np.repeat(b[:-1], sizes)
    fid = np.repeat(np.arange(F), sizes)
    I = np.full((F, N), -1, np.int64)
    I[fid, pos] = o
    return I, table.episode[o[b[:-1]]], table.step[o[b[:-1]]]


def simulate_batched(
    table: Table,
    policy: Policy,
    rho: float,
    seed: int = 0,
    oracle: bool = False,
    rows: np.ndarray | None = None,
    record: bool = False,
):
    """All frames that share a step index are decided in one
    call (episodes are independent). `rows` restricts the run to a subset of table rows (whole
    episodes). With record=True also returns per-row (age at decision, K+1 = no cache; call flag)."""
    rng = np.random.default_rng(seed)
    policy.reset(table, rng)
    I, fep, fstep = _layout(table, rows)
    M, K = len(table.step), table.err_cache.shape[1]
    last_call = np.full(table.track.max() + 1, -(10**6))
    credit = np.zeros(table.episode.max() + 1)
    chosen = np.full((M, 6), np.nan, np.float32)
    action = np.full(M, -1, np.int8)
    rec_age = np.full(M, K + 1, np.int16)
    for t in np.unique(fstep):
        f = np.flatnonzero(fstep == t)
        Ii = I[f]
        valid = Ii >= 0
        J = np.maximum(Ii, 0)
        tr = table.track[J]
        age = t - last_call[tr]
        cache_ok = valid & (age >= 1) & (age <= K)
        cache_err = table.err_cache[J, np.clip(age - 1, 0, K - 1)]
        cache_ok &= ~np.isnan(cache_err[..., 0])
        n = valid.sum(1)
        e = fep[f]
        credit[e] += rho * n
        budget = np.minimum(np.floor(credit[e] + 1e-9).astype(int), n)
        age_in = np.where(cache_ok, age, 10**6)
        ef = table.err_fast[J, 0]
        if oracle:
            best = np.where(cache_ok, np.minimum(cache_err[..., 0], ef), ef)
            s = (best - table.err_slow[J, 0]) * table.weight[J]
            use_cache = cache_ok & (cache_err[..., 0] < ef)
        else:
            s, fb = policy.score_batch(J, age_in, valid, table, rho)
            use_cache = cache_ok & fb
        s = np.where(valid, s, -np.inf)
        rank = np.empty_like(Ii)
        np.put_along_axis(
            rank, np.argsort(-s, axis=1, kind="stable"), np.arange(Ii.shape[1])[None].repeat(len(f), 0), 1
        )
        call = valid & (rank < budget[:, None])
        if oracle:
            call &= s > 0
        else:
            call &= s > policy.min_score  # unspent budget carries over within the episode
        err = np.where(use_cache[..., None], np.nan_to_num(cache_err), table.err_fast[J])
        err = np.where(call[..., None], table.err_slow[J], err)
        chosen[Ii[valid]] = err[valid]
        action[Ii[valid]] = np.where(call, 2, np.where(use_cache, 1, 0))[valid]
        rec_age[Ii[valid]] = np.where(cache_ok, age, K + 1)[valid]
        last_call[tr[call]] = t
        np.subtract.at(credit, e, call.sum(1))
    keep = action >= 0
    tb = Table(*(getattr(table, k)[keep] for k in table.__dataclass_fields__))
    out = metrics(tb, chosen[keep], action[keep])
    if record:
        return out, {"age": rec_age, "call": action == 2, "rows": np.flatnonzero(keep)}
    return out


def steps_to_next_call(table: Table, call: np.ndarray) -> np.ndarray:
    """For every row: steps until the same track is next called strictly later (large if never)."""
    o = np.lexsort((table.step, table.track))
    tr, st, c = table.track[o], table.step[o], call[o]
    nxt = np.full(len(o), 10**4, np.int64)
    run = 10**9
    # backward scan per track
    # next call strictly after position i within the same track
    out = np.full(len(o), 10**9, np.int64)
    for i in range(len(o) - 1, -1, -1):
        if i == len(o) - 1 or tr[i + 1] != tr[i]:
            run = 10**9
        out[i] = run
        if c[i]:
            run = st[i]
    nxt[o] = np.minimum(out - st, 10**4)
    return nxt


def target_sequences(row_feat: np.ndarray, target_row: np.ndarray, prev_row: np.ndarray):
    rows = np.concatenate([prev_row[:, L - 2 :: -1], target_row[:, None]], 1)  # oldest .. current
    ok = rows >= 0
    seq = row_feat[np.maximum(rows, 0)] * ok[..., None]
    return seq.astype(np.float16), ok


class LearnedPolicy(Policy):
    """Rank targets by call value, optionally adding the deployed cache-age bonus."""

    def __init__(self, model, row_feat, ep, K=10, dev="cuda", rule_fallback=False, lam=0.0):
        self.model = model.eval().to(dev)
        self.K, self.dev, self.lam = K, dev, lam
        self.rule_fallback = rule_fallback
        self.seq, self.ok = target_sequences(row_feat, ep.target_row, ep.prev_row)
        self.rel = ep.rel

    def score_batch(self, J, age, valid, table, rho):
        """J, age, valid: (frames, N). Returns score and cache-fallback flags, both (frames, N)."""
        F_, N = J.shape
        ok = valid & (age <= self.K)
        a = np.where(ok, age, self.K + 1)
        dis = np.where(ok, table.dis_cache[J, np.clip(a - 1, 0, self.K - 1)], np.nan)
        n = np.repeat(valid.sum(1), N)
        stepf = step_features(
            self.rel[J.ravel()], table.weight[J.ravel()], a.ravel(), dis.ravel(), n, self.K, rho
        ).reshape(F_, N, -1)
        seq = self.seq[J].astype(np.float32)
        sm = self.ok[J] & valid[..., None]
        outs = []
        with torch.no_grad():
            for c in range(0, F_, 2048):
                t = lambda x: torch.from_numpy(np.ascontiguousarray(x[c : c + 2048])).to(self.dev)
                o, _ = self.model(t(seq), t(sm), t(stepf), t(valid))
                outs.append(o.cpu().numpy())
        out = np.concatenate(outs)
        score = out[..., 3]
        if self.lam:
            score = score + self.lam * np.minimum(age, self.K + 1)
        use_cache = out[..., 2] < out[..., 1]
        fb = (age <= self.K) if self.rule_fallback else (use_cache & (age <= self.K))
        return score, fb


def record_runs(tab, fd, policies_rhos, rows=None):
    """Returns {"age","nxt": (R, Fr, MAXN) int16, "rho": (R,)} aligned with fd."""
    ages, nxts, rhos = [], [], []
    for pol, rho in policies_rhos:
        _, r = simulate_batched(tab, pol, rho, record=True, rows=rows)
        nx = steps_to_next_call(tab, r["call"])
        ok = fd.rows >= 0
        a = np.full(fd.rows.shape, K + 1, np.int16)
        a[ok] = r["age"][fd.rows[ok]]
        n = np.full(fd.rows.shape, 10**4, np.int16)
        n[ok] = np.minimum(nx[fd.rows[ok]], 10**4)
        ages.append(a)
        nxts.append(n)
        rhos.append(rho)
    return {"age": np.stack(ages), "nxt": np.stack(nxts), "rho": np.asarray(rhos, np.float32)}


def cat_runs(a, b):
    return b if a is None else {k: np.concatenate([a[k], b[k]]) for k in a}
