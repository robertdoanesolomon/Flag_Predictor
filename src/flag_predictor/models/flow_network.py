"""
Flow-network model (``flow_net``), December 2026.

The per-stretch hybrids (physics_models.ReservoirHybrid) start from the differential: they turn D(t0)
into a flow through the rating curve and let rain drive it from there. Two things go wrong with that:

* When the weirs hold the river, D says nothing about the flow, and the curve still has to give every
  extra m3/s some rise, so low water is forecast too high (band-calibration findings, Nov 2026).
* When a gauge datum moves (Osney, spring 2025), the starting flow moves with it.

This model starts from the *measured flows* instead, and only uses the differential at the last step:

    rain on each tributary -> soil -> quick / medium / groundwater stores -> tributary flow Q_i
        (every tributary starts at its own measured flow)
    tributaries -> reach store -> flow past the stretch Q
    D(t0 + h) = C(Q(h)) + what the river was above or below the curve at t0, fading with time

The flow-to-differential curve C is itself up to date: it is a learned curve g mixed with where the
river has actually sat at each flow over the last couple of months (``recent_offsets``), so a moved
gauge datum, weed or a new weir setting is picked up without retraining.

One model covers the three stretches, so they agree with each other, and most of it is learned from
flow records back to 2001 rather than from the differential (2017 on).

Each stretch is fed only by the tributaries, and so the rain gauges, upstream of it.

What holds by construction, every hour of the ten days:
* the forecast starts at the observed differential;
* more forecast rain never lowers it (every path from rain to Q is non-decreasing, C is a mix of two
  increasing curves, and the fading offset does not depend on forecast rain).
Tributary flow can only rise with rain in the last 7 days or in the forecast, as before. The differential
itself may also drift towards the curve in dry weather as the offset fades; how often and how far is
reported in EXPERIMENTS.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .physics_models import SmoothRatingCurve, _bounded, _unbound

HORIZON = 240
STEP_H = 3
N_STEP = HORIZON // STEP_H
STRETCHES = ['isis', 'godstow', 'wallingford']


@dataclass(frozen=True)
class Node:
    gauges: tuple        # rain gauges on this tributary
    area: float          # km2
    flow: str            # column of the flow frame with its measured flow


NODES: Dict[str, Node] = {
    'thames': Node(('Shorncote', 'Rapsgate', 'Stowell', 'Bourton', 'Swindon', 'Worsham', 'St', 'Eynsham'), 1609., 'Farmoor'),
    'evenlode': Node(('Chipping', 'Bourton', 'Eynsham'), 430., 'Cassington'),
    'cherwell': Node(('Grimsbury', 'Byfield', 'Bicester'), 906., 'CherwellOx'),
    'ock': Node(('Stanford', 'Abingdon'), 234., 'Ock'),
    'thame': Node(('Aylesbury', 'Wheatley'), 534., 'Wheatley'),
}
NODE_NAMES = list(NODES)
FEEDS = {'godstow': ['thames', 'evenlode'], 'isis': ['thames', 'evenlode', 'cherwell'],
         'wallingford': ['thames', 'evenlode', 'cherwell', 'ock', 'thame']}
FEED_MATRIX = np.array([[n in FEEDS[s] for n in NODE_NAMES] for s in STRETCHES], dtype=np.float32)   # (S, N)
Q_MIN = 0.05        # m3/s


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def drop_over_reading(hourly: pd.DataFrame) -> pd.DataFrame:
    """Blank gauges that read far *more* than their neighbours (gauge_qc only catches gauges that read
    less). Grimsbury reported 627 mm in Nov 2024 and 410 mm in Dec, 6-9x its neighbours.

    Trailing windows only, so the check gives the same answer live as in training: a day goes if the
    gauge had over 4x its neighbours' median + 15 mm that day, or over 2.5x + 15 mm over the last 10 days.
    """
    from ..data.gauge_qc import COORDS, RATIO, neighbours
    gauges = [c for c in hourly.columns if c in COORDS]
    out = hourly.copy()
    day = hourly.index.floor('D')
    daily = hourly[gauges].groupby(day).sum(min_count=1)
    for g in gauges:
        med = daily[neighbours(g, gauges)].median(axis=1) * RATIO.get(g, 1.0)
        one = daily[g] > 4 * med + 15
        ten = daily[g].rolling(10, min_periods=1).sum() > 2.5 * med.rolling(10, min_periods=1).sum() + 15
        bad = daily.index[(one | ten).fillna(False)]
        if len(bad):
            out.loc[day.isin(bad), g] = np.nan
    return out


def clean_gauges(hourly: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    from ..data.gauge_qc import clean_rain
    return clean_rain(drop_over_reading(hourly.astype(float)), verbose=verbose)[0]


def node_rain(rain: pd.DataFrame) -> pd.DataFrame:
    """(T, N) mean rain (mm/h) over each tributary's gauges, any of them that are reporting."""
    overall = rain.mean(axis=1)
    return pd.DataFrame({n: rain[[g for g in spec.gauges if g in rain.columns]].clip(lower=0).mean(axis=1)
                         .fillna(overall).fillna(0.0) for n, spec in NODES.items()})


def season_phase(index: pd.DatetimeIndex) -> np.ndarray:
    doy = index.dayofyear.to_numpy() + index.hour.to_numpy() / 24.0
    return np.cos(2 * np.pi * (doy - 172) / 365.25)


def wetness_index(rain: np.ndarray, season: np.ndarray, state=None, smax=(80., 200.), beta: float = 2.1,
                  tau_days: float = 45.) -> np.ndarray:
    """(T, N, len(smax)+1): soil wetness of fixed buckets run through the whole record, and a slow store of
    their drainage. Fixed parameters: these are inputs that carry the months-long memory, the network
    decides what to make of them."""
    T, N = rain.shape
    et = 0.012 + 0.11 * np.clip(season, 0, None)
    S, slow = (np.full((len(smax), N), 0.6), np.zeros(N)) if state is None else (np.array(state[0]), np.array(state[1]))
    out = np.empty((T, N, len(smax) + 1), dtype=np.float32)
    cap = np.asarray(smax)[:, None]
    a = 1 / (24 * tau_days)
    for t in range(T):
        p = rain[t]
        run = p * S ** beta
        S = np.minimum(np.maximum(S + (p - run - et[t] * S) / cap, 0.0), 1.0)
        slow += run[0] - a * slow
        out[t, :, :-1] = S.T
        out[t, :, -1] = slow
    return out


RAIN_WINDOWS = (3, 6, 12, 24, 48, 72, 120, 168, 336, 720)
FLOW_LAGS = (3, 6, 12, 24, 48, 72, 168)


@dataclass
class NetData:
    index: pd.DatetimeIndex
    X: np.ndarray            # (T, N, F) tributary features, unscaled, NaN where missing
    cols: List[str]
    crain: np.ndarray        # (T+1, N) cumulative rain (mm)
    season: np.ndarray       # (T,)
    q_now: np.ndarray        # (T, N) flow each tributary starts from (m3/s; estimated where not measured)
    q_obs: np.ndarray        # (T, N) measured flow (NaN gaps): the target
    reach: np.ndarray        # (T, S) flow arriving at the stretch, smoothed for travel time
    reach24: np.ndarray      # (T, S) mean log of that flow over the last 24 h
    ratio: np.ndarray        # (T, S) log(measured flow at the stretch / reach), 0 where not measured
    d: np.ndarray            # (T, S) differential (NaN gaps)
    d24: np.ndarray          # (T, S) its mean over the last 24 h
    base: Optional[np.ndarray] = None     # (S, K) long-run curve at CURVE_KNOTS
    recent: Optional[np.ndarray] = None   # (T, S, K) recent offsets from it

    def log_flow(self) -> np.ndarray:
        return np.log(np.clip(self.reach, 0.1, None)).astype(float) + self.ratio

    def set_curves(self, fit_mask: Optional[np.ndarray] = None, base: Optional[np.ndarray] = None) -> 'NetData':
        """Fit the long-run curves on fit_mask hours (or take base), then the recent offsets everywhere."""
        z, d = self.log_flow(), self.d.astype(float)
        self.base = (np.stack([base_curve(z[fit_mask, j], d[fit_mask, j]) for j in range(len(STRETCHES))])
                     if base is None else np.asarray(base, float))
        self.recent = np.stack([recent_offsets(z[:, j], d[:, j], self.base[j])[0] for j in range(len(STRETCHES))], 1)
        return self


# The recent curve: knots in log flow (m3/s), memory, width in log flow, and how much evidence it takes.
CURVE_KNOTS = np.linspace(math.log(1.5), math.log(300.0), 24)
RECENT_DAYS, RECENT_WIDTH, RECENT_PRIOR, RECENT_STEP = 60.0, 0.2, 8.0, 3


def base_curve(z: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Long-run differential at each knot: isotonic fit of d on log flow z, lightly smoothed."""
    from sklearn.isotonic import IsotonicRegression
    ok = np.isfinite(z) & np.isfinite(d)
    v = IsotonicRegression(out_of_bounds='clip').fit(z[ok], d[ok]).predict(CURVE_KNOTS)
    return np.maximum.accumulate(np.convolve(np.pad(v, 2, mode='edge'), [.1, .2, .4, .2, .1], 'valid'))


def recent_offsets(z: np.ndarray, d: np.ndarray, base: np.ndarray, state=None, keep: bool = True):
    """How far above the base curve the river has recently sat, at each knot: a mean of past residuals
    weighted by how recent (RECENT_DAYS) and how close in log flow (RECENT_WIDTH) they are, pulled to zero
    where there is little to go on. z, d: (T,) hourly. Returns ((T, K) or (K,) if not keep, state)."""
    K = len(CURVE_KNOTS)
    r = d - np.interp(z, CURVE_KNOTS, base)
    ok = np.isfinite(r)
    lam = math.exp(-RECENT_STEP / (24 * RECENT_DAYS))
    num, den, phase = state if state is not None else (np.zeros(K), np.zeros(K), 0)
    num, den = num.copy(), den.copy()
    out = np.zeros((len(z), K), np.float32) if keep else None
    for t in range(len(z)):
        if (t + phase) % RECENT_STEP == 0:
            num *= lam
            den *= lam
            if ok[t]:
                w = np.exp(-0.5 * ((z[t] - CURVE_KNOTS) / RECENT_WIDTH) ** 2)
                num += w * r[t]
                den += w
        if keep:
            out[t] = num / (den + RECENT_PRIOR)
    state = (num, den, (phase + len(z)) % RECENT_STEP)
    return (out if keep else (num / (den + RECENT_PRIOR)).astype(np.float32)), state


REACH_TAU = {'godstow': 4., 'isis': 6., 'wallingford': 24.}


def build_data(rain: pd.DataFrame, q_now: pd.DataFrame, q_obs: Optional[pd.DataFrame], diff: pd.DataFrame,
               sutton: Optional[pd.Series] = None, wet_state=None) -> NetData:
    """All frames hourly on one UTC index. rain: every gauge, cleaned; q_now / q_obs: columns NODE_NAMES;
    diff: columns STRETCHES; sutton: Thames flow at Sutton Courtenay. wet_state: the wetness buckets at the
    start of the frame (live runs, which only hold recent weeks; training runs them from 2000)."""
    idx = rain.index
    T, N = len(idx), len(NODE_NAMES)
    nr = node_rain(rain).to_numpy(float)
    season = season_phase(idx)
    crain = np.concatenate([np.zeros((1, N)), np.cumsum(nr, axis=0)])
    pos = np.arange(T)
    feats, cols = [], []

    def add(name, v):
        feats.append(np.asarray(v, dtype=np.float32))
        cols.append(name)

    q = q_now[NODE_NAMES].reindex(idx).to_numpy(float)
    q = np.clip(q, Q_MIN, None)
    lq = np.log(q)
    area = np.array([NODES[n].area for n in NODE_NAMES])
    add('lq', lq - np.log(area / 100))
    lq6 = pd.DataFrame(lq).rolling(6, min_periods=1).mean().to_numpy()
    for k in FLOW_LAGS:
        lag = np.full_like(lq, np.nan)
        lag[k:] = lq6[:-k]
        add(f'dlq{k}', lq - lag)
    for w in RAIN_WINDOWS:
        add(f'rain{w}', np.log1p(crain[pos + 1] - crain[np.maximum(0, pos + 1 - w)]))
    wet = wetness_index(nr, season, wet_state)
    add('wet80', wet[:, :, 0])
    add('wet200', wet[:, :, 1])
    add('slow', np.log1p(wet[:, :, 2]))
    add('slow_vs_q', np.log1p(wet[:, :, 2]) - lq)
    ang = 2 * np.pi * (idx.dayofyear.to_numpy() / 365.25)
    add('sin', np.repeat(np.sin(ang)[:, None], N, 1))
    add('cos', np.repeat(np.cos(ang)[:, None], N, 1))
    # flow arriving at each stretch: the sum of its tributaries, lagged by a linear reservoir
    reach = np.empty((T, 3), np.float64)
    for j, s in enumerate(STRETCHES):
        tot = (q * FEED_MATRIX[j]).sum(1)
        tot = pd.Series(tot).ffill()
        reach[:, j] = tot.ewm(alpha=1 - math.exp(-1 / REACH_TAU[s]), adjust=False).mean().to_numpy()
    lr = np.log(np.clip(reach, 0.1, None))
    ratio = np.zeros((T, 3), np.float32)
    if sutton is not None:
        j = STRETCHES.index('wallingford')
        here = sutton.reindex(idx).to_numpy(float) + q[:, NODE_NAMES.index('thame')]
        r = pd.Series(np.log(np.clip(here, 0.5, None)) - lr[:, j]).rolling(6, min_periods=3).mean().to_numpy()
        ratio[:, j] = np.nan_to_num(np.clip(r, -0.7, 0.7), nan=0.0)
    d = diff[STRETCHES].reindex(idx)
    d24 = d.rolling(24, min_periods=6).mean()
    # what the river itself is doing at the three stretches (missing before 2017)
    for j, s in enumerate(STRETCHES):
        v = d[s].interpolate(limit=6, limit_area='inside').ffill(limit=3)
        for k in (6, 24, 72):
            add(f'dd{k}_{s}', np.repeat((v.rolling(3, min_periods=1).mean() - v.shift(k).rolling(3, min_periods=1).mean())
                                        .to_numpy()[:, None], N, 1))
        add(f'd_{s}', np.repeat(v.to_numpy()[:, None], N, 1))
    reach24 = pd.DataFrame(lr + ratio).rolling(24, min_periods=6).mean().to_numpy()
    X = np.stack(feats, axis=-1)
    obs = (q_obs[NODE_NAMES].reindex(idx).to_numpy(np.float32) if q_obs is not None
           else np.full((T, N), np.nan, np.float32))
    return NetData(idx, X, cols, crain, season.astype(np.float32), q.astype(np.float32), obs,
                   reach.astype(np.float32), reach24.astype(np.float32), ratio, d.to_numpy(np.float32),
                   d24.to_numpy(np.float32))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FlowNetwork(nn.Module):
    """See the module docstring. Three-hour steps."""

    N_MEDIUM = 3
    # per tributary: (low, high, start), hours / mm
    RANGES = {
        'k_quick': (2., 48., 9.), 'k_medium': (4., 96., 18.), 'k_slow': (100., 4000., 500.),
        'k_channel': (2., 72., 14.), 'beta': (0.3, 6., 2.1), 'smax': (20., 400., 80.),
        'et_base': (0., 0.1, 0.012), 'et_summer': (0., 0.3, 0.11), 'gain': (0.3, 2.5, 1.0),
    }
    # per stretch
    S_RANGES = {'k_reach': (1., 60., 8.), 'tau_ratio': (12., 1000., 200.),
                'tau_slow': (24., 3000., 500.), 'tau_fast': (1., 120., 12.)}

    def __init__(self, n_features: int, d_lo, d_hi, hidden: int = 64, dropout: float = 0.2,
                 z_min: float = math.log(1.0), z_max: float = math.log(400.0)):
        super().__init__()
        N, S = len(NODE_NAMES), len(STRETCHES)
        self.register_buffer('feed', torch.from_numpy(FEED_MATRIX.copy()))
        self.register_buffer('area', torch.tensor([NODES[n].area / 3.6 for n in NODE_NAMES]))   # m3/s per mm/h
        self.trunk = nn.Sequential(nn.Linear(n_features + N, hidden), nn.SiLU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout))
        # wetness, groundwater share, quick and medium fill, 3 medium shares; then shifts of
        # k_quick, k_medium, beta, runoff split
        self.n_state = 4 + self.N_MEDIUM
        self.head = nn.Linear(hidden, self.n_state + 4)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.raw = nn.ParameterDict({k: nn.Parameter(torch.full((N,), _unbound(init, lo, hi)))
                                     for k, (lo, hi, init) in self.RANGES.items()})
        self.split = nn.Parameter(torch.tensor([[0.0, 1.17, 0.29]]).repeat(N, 1))
        k0 = torch.tensor([_unbound({'godstow': 4., 'isis': 6., 'wallingford': 24.}[s], 1., 60.) for s in STRETCHES])
        self.s_raw = nn.ParameterDict({k: nn.Parameter(torch.full((S,), _unbound(init, lo, hi)))
                                       for k, (lo, hi, init) in self.S_RANGES.items()})
        with torch.no_grad():
            self.s_raw['k_reach'].copy_(k0)
        self.recent_weight = nn.Parameter(torch.full((S,), 1.0))      # sigmoid: share of the recent curve
        self.register_buffer('knots', torch.from_numpy(CURVE_KNOTS.astype(np.float32)))
        self.rating = nn.ModuleList([SmoothRatingCurve(d_lo[j], d_hi[j], z_min, z_max, n_knots=20) for j in range(S)])

    def par(self, name, shift=None):
        lo, hi, _ = self.RANGES[name]
        raw = self.raw[name]
        return _bounded(raw if shift is None else raw + shift, lo, hi)

    def spar(self, name):
        lo, hi, _ = self.S_RANGES[name]
        return _bounded(self.s_raw[name], lo, hi)

    @staticmethod
    def increasing(tab: torch.Tensor) -> torch.Tensor:
        """Nearest increasing curve (mean of the running max from below and running min from above)."""
        up = torch.cummax(tab, -1).values
        down = torch.flip(torch.cummin(torch.flip(tab, [-1]), -1).values, [-1])
        return 0.5 * (up + down)

    def curve(self, z: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        """z: (B, K, S) log flow; tab: (B, S, knots) the recent curve, increasing -> differential."""
        g = torch.stack([self.rating[j](z[..., j]) for j in range(len(self.rating))], -1)
        lo, hi = self.knots[0], self.knots[-1]
        u = ((z.clamp(lo, hi) - lo) / (self.knots[1] - lo)).clamp(max=len(self.knots) - 1.001)
        i = u.floor().long()
        zt, it = (u - i).transpose(1, 2), i.transpose(1, 2)
        r = (tab.gather(2, it) * (1 - zt) + tab.gather(2, it + 1) * zt).transpose(1, 2)
        a = torch.sigmoid(self.recent_weight)
        return (1 - a) * g + a * r

    def initial_state(self, x: torch.Tensor, rain24: torch.Tensor, rain168: torch.Tensor, q0: torch.Tensor):
        """x: (B, N, F). Returns the stores (mm) and the per-forecast parameter shifts."""
        B, N, _ = x.shape
        eye = torch.eye(N, device=x.device)[None].expand(B, -1, -1)
        out = self.head(self.trunk(torch.cat([x, eye], -1)))
        return out[..., :self.n_state], torch.tanh(out[..., self.n_state:] / 2) * 2

    def forward(self, x, rain, season, rain24, rain168, q0, reach0, ratio0, z24, d0, d24, recent):
        """
        x (B, N, F) scaled features; rain (B, K, N) mm per 3 h step; season (B, K); rain24 / rain168 (B, N) mm;
        q0 (B, N) m3/s; reach0, ratio0, z24, d0, d24 (B, S); recent (B, S, knots) recent curve, m.
        Returns D (B, K, S) at hours 3, 6, ... 240 and tributary flow (B, K, N) m3/s.
        """
        dt = float(STEP_H)
        st, mod = self.initial_state(x, rain24, rain168, q0)
        k_q, k_m = self.par('k_quick', mod[..., 0]), self.par('k_medium', mod[..., 1])
        beta = self.par('beta', mod[..., 2])
        k_s, k_c, smax, gain = (self.par(k) for k in ('k_slow', 'k_channel', 'smax', 'gain'))
        shift = mod[..., 3]
        split = torch.softmax(self.split[None] + torch.stack([shift, torch.zeros_like(shift), -shift], -1), -1)
        a_q, a_m, a_s, a_c = (1 - torch.exp(-dt / k) for k in (k_q, k_m, k_s, k_c))
        s = torch.sigmoid(st[..., 0] + 0.5)
        rho = torch.sigmoid(st[..., 1])
        r24, r168 = rain24 * gain, rain168 * gain
        quick = torch.sigmoid(st[..., 2] - 2) * r24
        med = torch.sigmoid(st[..., 3] - 2) * r168
        share = torch.softmax(st[..., 4:4 + self.N_MEDIUM], -1)
        m1, m2, m3 = med * share[..., 0], med * share[..., 1], med * share[..., 2]
        qmm = q0 / self.area * dt                       # mm per step
        ch = qmm * (1 - a_c) / a_c
        slow = rho * qmm * (1 - a_s) / a_s
        et = dt * (self.par('et_base')[None, None] + self.par('et_summer')[None, None] * season.clamp(min=0)[..., None])
        f_q, f_m, f_s = split[..., 0], split[..., 1], split[..., 2]
        p_all = rain.clamp(min=0) * gain
        reach = reach0 * torch.ones_like(ratio0)
        a_r = 1 - torch.exp(-dt / self.spar('k_reach'))
        q_out, r_out = [], []
        q_prev = q0
        for t in range(rain.shape[1]):
            p = p_all[:, t]
            run = p * s.clamp(min=1e-4) ** beta
            s = torch.clamp(s + (p - run - et[:, t] * s) / smax, 0., 1.)
            quick = quick + f_q * run
            o = a_q * quick
            quick = quick - o
            m1 = m1 + f_m * run
            o1 = a_m * m1
            m1 = m1 - o1
            m2 = m2 + o1
            o2 = a_m * m2
            m2 = m2 - o2
            m3 = m3 + o2
            o3 = a_m * m3
            m3 = m3 - o3
            slow = slow + f_s * run
            os = a_s * slow
            slow = slow - os
            ch = ch + o + o3 + os
            qo = a_c * ch
            ch = ch - qo
            q_now = qo * self.area / dt
            q_out.append(q_now)
            reach = reach + a_r * (0.5 * (q_prev + q_now) @ self.feed.T - reach)
            r_out.append(reach)
            q_prev = q_now
        Q = torch.stack(q_out, 1)
        h = dt * torch.arange(1, rain.shape[1] + 1, device=rain.device, dtype=rain.dtype)[None, :, None]
        z = torch.log(torch.stack(r_out, 1).clamp(min=0.1)) + ratio0[:, None] * torch.exp(-h / self.spar('tau_ratio'))
        z0 = torch.log(reach0.clamp(min=0.1)) + ratio0
        tab = self.increasing(recent)
        slow_off = d24 - self.curve(z24[:, None], tab)[:, 0]
        fast_off = d0 - self.curve(z0[:, None], tab)[:, 0] - slow_off
        D = (self.curve(z, tab) + slow_off[:, None] * torch.exp(-h / self.spar('tau_slow'))
             + fast_off[:, None] * torch.exp(-h / self.spar('tau_fast')))
        return D, Q

    def describe(self) -> Dict[str, float]:
        out = {}
        for k in self.RANGES:
            for n, v in zip(NODE_NAMES, self.par(k).tolist()):
                out[f'{k}_{n}'] = v
        for k in self.S_RANGES:
            for s, v in zip(STRETCHES, self.spar(k).tolist()):
                out[f'{k}_{s}'] = v
        return out


def to_hourly(d0: np.ndarray, D: np.ndarray) -> np.ndarray:
    """(N, 241) hourly path from d0 (N,) and D (N, K) at 3-hour steps (monotone cubic, so no overshoot)."""
    from scipy.interpolate import PchipInterpolator
    x = np.arange(0, HORIZON + 1, STEP_H)
    knots = np.concatenate([d0[:, None], D], 1).astype(float)
    bad = ~np.isfinite(knots).all(1)            # a tributary with no flow at t0: no forecast
    out = PchipInterpolator(x, np.where(bad[:, None], 0.0, knots), axis=1)(np.arange(HORIZON + 1))
    out[bad] = np.nan
    return out


# ---------------------------------------------------------------------------
# Batches and training
# ---------------------------------------------------------------------------

class Scaler:
    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)

    @classmethod
    def fit(cls, X):
        m, s = np.nanmean(X, axis=(0, 1)), np.nanstd(X, axis=(0, 1))
        s[~np.isfinite(s) | (s < 1e-6)] = 1.0
        return cls(np.nan_to_num(m), s)

    def __call__(self, X):
        return np.clip(np.nan_to_num((X - self.mean) / self.std, nan=0.0), -6, 6).astype(np.float32)


class Batches:
    def __init__(self, data: NetData, scaler: Scaler):
        self.d = data
        self.X = torch.from_numpy(scaler(data.X))
        t = torch.from_numpy
        # ten dry days after the record's end, so a forecast can start at its last hour
        after = pd.date_range(data.index[-1] + pd.Timedelta(hours=1), periods=HORIZON + 1, freq='1h')
        self.crain = t(np.concatenate([data.crain, np.repeat(data.crain[-1:], HORIZON + 1, 0)]))   # float64: long sums
        self.season = t(np.concatenate([data.season, season_phase(after).astype(np.float32)]))
        self.q_now, self.q_obs = t(data.q_now), t(np.clip(np.nan_to_num(data.q_obs, nan=0.0), 0.0, None))
        self.q_ok = t(np.isfinite(data.q_obs) & (data.q_obs > Q_MIN))
        self.reach, self.reach24, self.ratio = t(data.reach), t(data.reach24), t(data.ratio)
        self.y, self.y_ok = t(np.nan_to_num(data.d, nan=0.0)), t(np.isfinite(data.d))
        self.d24 = t(np.where(np.isfinite(data.d24), data.d24, np.nan_to_num(data.d, nan=0.0)).astype(np.float32))
        self.recent = t((data.base[None] + data.recent).astype(np.float32))
        self.off = STEP_H * torch.arange(1, N_STEP + 1)
        self.winter = t(np.isin(data.index.month.to_numpy(), (11, 12, 1, 2, 3)))

    def inputs(self, t0, rain: Optional[torch.Tensor] = None):
        k = torch.as_tensor(t0, dtype=torch.long)
        fut = k[:, None] + self.off[None]
        if rain is None:
            c = self.crain
            rain = (c[fut + 1] - c[fut + 1 - STEP_H]).float()
        c1 = self.crain[k + 1]
        r24 = (c1 - self.crain[(k + 1 - 24).clamp(min=0)]).float()
        r168 = (c1 - self.crain[(k + 1 - 168).clamp(min=0)]).float()
        return dict(x=self.X[k], rain=rain, season=self.season[fut], rain24=r24, rain168=r168, q0=self.q_now[k],
                    reach0=self.reach[k], ratio0=self.ratio[k], z24=self.reach24[k], d0=self.y[k], d24=self.d24[k],
                    recent=self.recent[k])

    def targets(self, t0):
        k = torch.as_tensor(t0, dtype=torch.long)
        fut = k[:, None] + self.off[None]
        return self.y[fut], self.y_ok[fut] & self.y_ok[k][:, None], self.q_obs[fut], self.q_ok[fut], self.winter[k]


DEFAULTS = dict(epochs=14, batch=256, lr=2e-3, phys_lr=1e-2, hidden=128, dropout=0.2, w_flow=0.2, winter=1.5,
                w1=2.0, w2=1.5, w3=1.0, stride=5, flow_stride=10, seed=0, weight_decay=1e-4, ema=0.99,
                scale_d=(0.31, 0.36, 0.61), drop=())


def loss_fn(model, b, y, y_ok, q, q_ok, winter, cfg):
    D, Q = model(**b)
    h = STEP_H * torch.arange(1, N_STEP + 1)
    w = torch.where(h <= 24, cfg['w1'], torch.where(h <= 72, cfg['w2'], cfg['w3']))[None, :, None]
    ww = torch.where(winter, cfg['winter'], 1.0)[:, None, None]
    m = y_ok.float() * w * ww / torch.tensor(cfg['scale_d'])
    ld = ((D - y).abs() * m).sum() / (y_ok.float() * w * ww).sum().clamp(min=1)
    mq = q_ok.float() * w * ww
    lq = ((torch.log(Q + 0.3) - torch.log(q + 0.3)).abs() * mq).sum() / mq.sum().clamp(min=1)
    return ld + cfg['w_flow'] * lq, float(ld.detach()), float(lq.detach())


def make_model(data: NetData, train_t: np.ndarray, cfg: Dict) -> FlowNetwork:
    before = data.index[train_t.max()]
    lo, hi, pairs = [], [], []
    for j in range(len(STRETCHES)):
        ok = np.isfinite(data.d[:, j]) & np.isfinite(data.reach[:, j]) & np.asarray(data.index <= before)
        lo.append(float(np.nanquantile(data.d[ok, j], 0.002)) - 0.03)
        hi.append(float(np.nanmax(data.d[ok, j])) + 0.3)
        pairs.append((np.log(np.clip(data.reach[ok, j], 0.1, None)) + data.ratio[ok, j], data.d[ok, j]))
    model = FlowNetwork(data.X.shape[-1], lo, hi, hidden=cfg['hidden'], dropout=cfg['dropout'])
    for j, (z, d) in enumerate(pairs):
        model.rating[j].init_from_data(z, d)
        with torch.no_grad():   # the start keeps a small slope at low flow; let training flatten it
            model.rating[j].slope_raw.clamp_(min=math.log(math.expm1(0.003)))
    return model


def valid_starts(data: NetData, min_obs: int = 60) -> np.ndarray:
    """(T, S+1) bool: usable starts per stretch, and (last column) for the flows."""
    T = len(data.index)
    ok_x = np.isfinite(data.q_now).all(1) & np.isfinite(data.reach).all(1)
    ok_x[:24 * 200] = False
    out = np.zeros((T, len(STRETCHES) + 1), bool)
    end = T - HORIZON - 1
    for j in range(len(STRETCHES)):
        f = np.isfinite(data.d[:, j])
        c = np.concatenate([[0], np.cumsum(f)])
        n = np.zeros(T)
        n[:end] = c[np.arange(end) + HORIZON + 1] - c[np.arange(end) + 1]
        out[:, j] = ok_x & f & (n >= STEP_H * min_obs)
    out[:, -1] = ok_x
    out[end:] = False
    return out


def train(data: NetData, train_mask: np.ndarray, cfg: Optional[Dict] = None, val_t: Optional[np.ndarray] = None,
          verbose: bool = True):
    """train_mask (T,) bool: hours a training forecast may start at (its ten days must be in the training period)."""
    import copy
    cfg = {**DEFAULTS, **(cfg or {})}
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    ok = valid_starts(data)
    d_t = np.where(train_mask & ok[:, :3].any(1))[0]
    f_t = np.where(train_mask & ok[:, 3] & ~ok[:, :3].any(1))[0]
    scaler = Scaler.fit(data.X[np.concatenate([d_t[::7], f_t[::29]])])
    for i, c in enumerate(data.cols):               # inputs left out of this model
        if any(c.startswith(p) for p in cfg['drop']):
            scaler.std[i] = np.inf
    b = Batches(data, scaler)
    model = make_model(data, d_t, cfg)
    ema = copy.deepcopy(model)
    phys = [p for n, p in model.named_parameters() if n.startswith(('raw', 's_raw', 'split', 'rating', 'recent_weight'))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(('raw', 's_raw', 'split', 'rating', 'recent_weight'))]
    opt = torch.optim.AdamW([{'params': rest, 'lr': cfg['lr'], 'weight_decay': cfg['weight_decay']},
                             {'params': phys, 'lr': cfg['phys_lr'], 'weight_decay': 0.0}])
    n_ep = len(d_t) // cfg['stride'] + len(f_t) // cfg['flow_stride']
    steps = cfg['epochs'] * (n_ep // cfg['batch'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [cfg['lr'], cfg['phys_lr']], total_steps=steps + 1, pct_start=0.15)
    hist = []
    for ep in range(cfg['epochs']):
        model.train()
        pick = np.concatenate([rng.choice(d_t, len(d_t) // cfg['stride'], replace=False),
                               rng.choice(f_t, len(f_t) // cfg['flow_stride'], replace=False)])
        rng.shuffle(pick)
        tot = np.zeros(2)
        nb = len(pick) // cfg['batch']
        for i in range(nb):
            t0 = pick[i * cfg['batch']:(i + 1) * cfg['batch']]
            loss, ld, lq = loss_fn(model, b.inputs(t0), *b.targets(t0), cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += (ld, lq)
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm.detach(), 1 - cfg['ema'])
        rec = {'epoch': ep + 1, 'train_d': tot[0] / nb, 'train_q': tot[1] / nb}
        if val_t is not None and (ep % 3 == 2 or ep == cfg['epochs'] - 1):
            rec['val'] = val_mae(ema, b, val_t)
        hist.append(rec)
        if verbose and ('val' in rec or ep == 0):
            print({k: (np.round(v, 4).tolist() if not isinstance(v, int) else v) for k, v in rec.items()}, flush=True)
    ema.eval()
    return ema, scaler, cfg, hist


@torch.no_grad()
def val_mae(model, b: Batches, t: np.ndarray, bs: int = 1024) -> list:
    model.eval()
    num, den = torch.zeros(3), torch.zeros(3)
    for i in range(0, len(t), bs):
        D, _ = model(**b.inputs(t[i:i + bs]))
        y, ok, *_ = b.targets(t[i:i + bs])
        num += ((D - y).abs() * ok).sum((0, 1))
        den += ok.sum((0, 1))
    return (num / den.clamp(min=1)).tolist()


@torch.no_grad()
def predict(models, data: NetData, t0: np.ndarray, rain: Optional[np.ndarray] = None, bs: int = 1024) -> np.ndarray:
    """(n, 241, S) hourly differentials, mean of ``models`` [(model, scaler), ...]. rain: (n, 80, N) mm per 3 h
    step to use instead of the rain that fell."""
    out = 0.0
    for model, scaler in models:
        b = Batches(data, scaler)
        o = [model(**b.inputs(t0[i:i + bs], None if rain is None else torch.from_numpy(rain[i:i + bs])))[0].numpy()
             for i in range(0, len(t0), bs)]
        out = out + np.concatenate(o) / len(models)
    d0 = data.d[t0]
    return np.stack([to_hourly(np.nan_to_num(d0[:, j]), out[:, :, j]) for j in range(len(STRETCHES))], -1)


def save(model, scaler: Scaler, cfg: Dict, data: NetData, path, trained_to: str) -> None:
    torch.save({'state': model.state_dict(), 'mean': torch.from_numpy(scaler.mean), 'std': torch.from_numpy(scaler.std),
                'cols': data.cols, 'base': torch.from_numpy(data.base), 'hidden': cfg['hidden'], 'dropout': cfg['dropout'], 'trained_to': trained_to,
                'd_lo': [r.d_lo for r in model.rating]}, path)


def load(path):
    z = torch.load(path, map_location='cpu', weights_only=True)
    n = len(z['cols'])
    model = FlowNetwork(n, z['d_lo'], [1.0] * len(STRETCHES), hidden=z['hidden'], dropout=z['dropout'])
    model.load_state_dict(z['state'])
    model.eval()
    return model, Scaler(z['mean'].numpy(), z['std'].numpy()), z
