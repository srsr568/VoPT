"""FAST, the cache refresh networks, and VoP-Former."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from loader import FT, FUT, HIST

DT = 0.2
T = DT * np.arange(1, FUT + 1)  # 0.2 .. 5.0 s


def _fit(hist: np.ndarray, window: int, degree: int):
    """Least-squares polynomial fit over the last `window` points; returns v, a (ft/s, ft/s^2)."""
    h = hist[:, -window:]
    t = DT * np.arange(-window + 1, 1)
    ok = ~np.isnan(h[..., 0])
    v = np.zeros(h.shape[::2][:1] + (2,), np.float64)
    a = np.zeros_like(v)
    A = np.stack([t**k for k in range(degree + 1)], 1)  # (W, deg+1)
    full = ok.all(1)
    if full.any():
        coef = np.linalg.lstsq(A, h[full].transpose(1, 0, 2).reshape(window, -1), rcond=None)[0]
        coef = coef.reshape(degree + 1, -1, 2)
        v[full] = coef[1]
        if degree >= 2:
            a[full] = 2 * coef[2]
    # rows with gaps: finite difference of the last two valid points
    for i in np.flatnonzero(~full):
        idx = np.flatnonzero(ok[i])
        if len(idx) >= 2:
            v[i] = (h[i, idx[-1]] - h[i, idx[-2]]) / (DT * (idx[-1] - idx[-2]))
    return v, a


def physics(
    hist: np.ndarray, v_window: int = 3, a_window: int = 16, tau_lon: float = 0.5, tau_lat: float = 0.5
) -> np.ndarray:
    """Default FAST predictor (parameters chosen on ValSet by grid search):
    short-window velocity, long-window acceleration that decays with tau_lon,
    lateral velocity that decays with tau_lat (lane keeping)."""
    v, _ = _fit(hist, v_window, 1)
    _, a = _fit(hist, a_window, 2)
    a = np.clip(a, -9.8, 9.8)
    p = np.empty((len(hist), FUT, 2))
    p[..., 0] = v[:, 0, None] * tau_lat * (1 - np.exp(-T / tau_lat))
    q = a[:, 1, None] * tau_lon * (T + tau_lon * (np.exp(-T / tau_lon) - 1))
    p[..., 1] = np.maximum.accumulate(np.maximum(v[:, 1, None] * T + q, 0), 1)
    return p.astype(np.float32)


ROW_DIM = 10
STEP_DIM = 10


def row_features(hist: np.ndarray) -> np.ndarray:
    h = np.nan_to_num(hist)
    v, _ = _fit(hist, 3, 1)
    _, a = _fit(hist, HIST, 2)
    f = np.zeros((len(hist), ROW_DIM), np.float32)
    f[:, 0] = np.linalg.norm(v, axis=1) * FT
    f[:, 1] = v[:, 0] * FT
    f[:, 2] = a[:, 1] * FT
    f[:, 3] = a[:, 0] * FT
    f[:, 4] = (h[:, -1, 0] - h[:, 0, 0]) * FT
    mid = h[:, HIST // 2]
    f[:, 5] = np.abs(mid[:, 0] - 0.5 * (h[:, 0, 0] + h[:, -1, 0])) * FT
    # FAST issued 1 s (5 steps) ago, compared with what happened since
    past = np.full_like(hist, np.nan)
    past[:, 5:] = hist[:, :-5] - hist[:, -6:-5]  # re-centre on the old current point
    pred = physics(past)[:, :5]  # 0.2..1.0 s after the old current point
    obs = hist[:, -5:] - hist[:, -6:-5]
    e = np.linalg.norm(pred - obs, axis=-1) * FT
    f[:, 6] = np.nan_to_num(e.mean(1), nan=0.0)
    f[:, 7] = np.nan_to_num(np.abs(pred[:, -1, 0] - obs[:, -1, 0]) * FT, nan=0.0)
    f[:, 8] = np.nan_to_num(np.abs(pred[:, -1, 1] - obs[:, -1, 1]) * FT, nan=0.0)
    f[:, 9] = np.isnan(hist[:, 0, 0]).astype(np.float32)  # short history flag
    return f


def step_features(
    rel: np.ndarray,
    weight: np.ndarray,
    age: np.ndarray,
    dis: np.ndarray,
    n_in_frame: np.ndarray,
    K: int,
    rho=0.0,
) -> np.ndarray:
    f = np.zeros((len(rel), STEP_DIM), np.float32)
    f[:, 0] = rel[:, 0] / 30.0
    f[:, 1] = rel[:, 1]
    f[:, 2] = rel[:, 2]
    f[:, 3] = np.minimum(rel[:, 3], 10.0) / 10.0
    f[:, 4] = weight
    avail = age <= K
    f[:, 5] = np.where(avail, age, K + 1) / K
    f[:, 6] = avail
    f[:, 7] = np.where(avail, np.nan_to_num(dis, nan=0.0), 0.0)
    f[:, 8] = n_in_frame / 10.0
    f[:, 9] = rho  # call budget of the deployment (scalar or per row)
    return f


KNOTS = 6
K = 10


def refresh_inputs(rf_rows, fast_pred, cache_pred, age, slow_info=None):
    """rf_rows (n,10) row features, fast/cache (n,25,2) feet, age (n,). Returns (n, D) float32.
    slow_info (n, S): optional self-report the slow model stored with its cached prediction."""
    d = (cache_pred - fast_pred) * FT
    dis = np.linalg.norm(d, axis=-1)[:, [4, 9, 14, 19, 24]]
    lat = np.abs(d[:, [4, 14, 24], 0])
    lon = np.abs(d[:, [4, 14, 24], 1])
    parts = [rf_rows, age[:, None] / K, np.log1p(dis), np.log1p(lat), np.log1p(lon)]
    if slow_info is not None:
        parts.append(slow_info)
    return np.concatenate(parts, 1).astype(np.float32)


class Refresh(nn.Module):
    def __init__(self, d_in, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * KNOTS),
        )
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        t = torch.linspace(0, 1, 25)
        k = torch.linspace(0, 1, KNOTS)
        w = torch.clamp(1 - (t[:, None] - k[None]).abs() * (KNOTS - 1), min=0)
        self.register_buffer("basis", w / w.sum(1, keepdim=True))

    def forward(self, x, fp, cp):
        z = self.net((x - self.mu) / self.sd).reshape(-1, 2, KNOTS)
        a = torch.sigmoid(z) @ self.basis.T  # (n, 2 axes, 25)
        a = a.transpose(1, 2)  # (n, 25, 2)
        return a * fp + (1 - a) * cp, a


def verify_features(split, slow, src, dst, age, cp, fp, rf_rows, si):
    """Returns model inputs x and the anchored cache (both float32)."""
    pnow = slow[src, age - 1] + split.pos[src]  # cache's position for 'now'
    e = (pnow - split.pos[dst]).astype(np.float32)  # feet, x lateral / y longitudinal
    anc = (cp - e[:, None, :]).astype(np.float32)
    v_pred = (slow[src, np.minimum(age, 24)] - slow[src, age - 1]) / DT
    h = split.hist[dst]
    v_obs = np.nan_to_num((h[:, -1] - h[:, -2]) / DT)
    dv = (v_pred - v_obs) * FT
    em = e * FT
    extra = np.concatenate(
        [
            np.sign(em) * np.log1p(np.abs(em)),
            np.log1p(np.linalg.norm(em, axis=1))[:, None],
            np.sign(dv) * np.log1p(np.abs(dv)),
        ],
        1,
    )
    base = refresh_inputs(rf_rows, fp, cp, age, si)
    return np.concatenate([base, extra], 1).astype(np.float32), anc


class Refresh2(nn.Module):
    def __init__(self, d_in, hidden=128, n_cand=3):
        super().__init__()
        self.n_cand = n_cand
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * KNOTS * n_cand),
        )
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        t = torch.linspace(0, 1, 25)
        k = torch.linspace(0, 1, KNOTS)
        w = torch.clamp(1 - (t[:, None] - k[None]).abs() * (KNOTS - 1), min=0)
        self.register_buffer("basis", w / w.sum(1, keepdim=True))

    def forward(self, x, fp, cp, anc):
        z = self.net((x - self.mu) / self.sd).reshape(-1, 2, KNOTS, self.n_cand)
        a = torch.softmax(z, -1)  # (n, 2, KNOTS, 3)
        a = torch.einsum("nakc,tk->ntac", a, self.basis)  # (n, 25, 2, 3)
        cand = torch.stack([fp, cp, anc], -1)  # (n, 25, 2, 3)
        return (a * cand).sum(-1), a

    @torch.no_grad()
    def apply(self, x, fp, cp, anc, dev="cuda", chunk=200_000):
        out = []
        for s in range(0, len(x), chunk):
            t = lambda v: torch.from_numpy(np.ascontiguousarray(v[s : s + chunk])).to(dev)
            out.append(self(t(x), t(fp), t(cp), t(anc))[0].cpu().numpy())
        return np.concatenate(out)


def shift_torch(P, fut, a):
    """P, fut: (B,25,2) relative to the origin at torch. Returns the cached prediction re-centred at t+a
    (B,25,2) with the shift_cached convention (linear extrapolation past the cached horizon) and the
    truth at t+a with a validity mask (B,25)."""
    B = P.shape[0]
    j = torch.arange(25, device=P.device)[None].expand(B, 25)
    src = j + a[:, None]  # index into P / fut
    o = fut[torch.arange(B, device=P.device), a - 1]  # position at t+a relative to t
    vel = P[:, -1] - P[:, -2]
    over = (src - 24).clamp(min=0).float()[..., None]
    c = torch.gather(P, 1, src.clamp(max=24)[..., None].expand(B, 25, 2)) + over * vel[:, None] - o[:, None]
    valid = src <= 24
    truth = torch.gather(fut, 1, src.clamp(max=24)[..., None].expand(B, 25, 2)) - o[:, None]
    return c, truth, valid


def reuse_loss(P, F_, H, rm, rng):
    """Relative trajectories in feet. P and F_ are (B,25,2), H is (B,16,2) on CPU."""
    dev = P.device
    B = P.shape[0]
    a_np = rng.integers(1, K + 1, size=B)
    a = torch.from_numpy(a_np).to(dev)
    S = np.concatenate([H, F_.detach().cpu().numpy()], 1)  # (B, 41, 2), t at index 15
    idx = a_np[:, None] + np.arange(16)[None]  # history window ending at t+a
    Ha = np.take_along_axis(S, idx[..., None], 1) - S[np.arange(B), 15 + a_np][:, None]
    fp = physics(Ha).astype(np.float32)
    c, truth, valid = shift_torch(P, F_, a)
    x = refresh_inputs(row_features(Ha), fp, c.detach().cpu().numpy(), a_np)
    fpt = torch.from_numpy(fp).to(dev)
    with torch.no_grad():
        _, alpha = rm(torch.from_numpy(x).to(dev), fpt, c.detach())
    r = alpha * fpt + (1 - alpha) * c
    e = (((r - truth) ** 2).sum(-1) + 1e-6).sqrt() * FT
    reuse = (e * valid).sum() / valid.sum()
    return reuse


L = 10


class VoPFormer(nn.Module):
    """Value-of-Prediction Transformer (ours).

    temporal causal encoder per target -> fuse step features -> cross-agent attention
    within the frame -> heads for log-error of SLOW, FAST, CACHE with log-variances.
    """

    def __init__(self, d=64, heads=4, t_layers=2, a_layers=1, cross_agent=True):
        super().__init__()
        self.inp = nn.Linear(ROW_DIM, d)
        self.pos = nn.Parameter(torch.zeros(L, d))
        self.missing = nn.Parameter(torch.zeros(d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(enc, t_layers, enable_nested_tensor=False)
        self.step = nn.Sequential(nn.Linear(STEP_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.cross_agent = cross_agent
        if cross_agent:
            enc2 = nn.TransformerEncoderLayer(
                d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True
            )
            self.agents = nn.TransformerEncoder(enc2, a_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, 8)  # mu_slow, mu_fast, mu_cache, value, logvar x4
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
        self.register_buffer("causal", causal)

    def forward(self, seq, seq_mask, step, tmask):
        B, N = seq.shape[:2]
        valid = seq_mask.reshape(B * N, L, 1).float()
        # missing (pre-entry) steps get a learned token instead of a padding mask, so no query is empty
        x = self.inp(seq.reshape(B * N, L, -1)) * valid + self.missing * (1 - valid) + self.pos
        h = self.temporal(x, mask=self.causal)[:, -1].reshape(B, N, -1)
        z = self.fuse(torch.cat([h, self.step(step)], -1))
        if self.cross_agent:
            z = self.agents(z, src_key_padding_mask=~tmask)
        o = self.head(z)
        return o[..., :4], o[..., 4:].clamp(-6, 6)
