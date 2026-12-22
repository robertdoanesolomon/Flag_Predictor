"""
Farmoor flow while its gauge is offline, from the other live EA gauges (fit_farmoor_fallback.py).

Log flow is a ridge fit on hinge functions of the readings now and up to two days ago, one fit per group:
  up    levels upstream: Cricklade, Hannington Bridge, Fairford (Coln), Worsham (Windrush)
  down  flows at Sutton Courtenay (below Oxford), on the Cherwell and on the Thame
  both  all of them
The best group whose gauges all report is used for the whole gap, so that one failed gauge costs accuracy,
not the estimate. It is anchored to Farmoor's last real reading; the correction fades with a 7-day memory.
With no group left, hybrid_live falls back to the differentials (estimate_flow).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

MAP_FILE = 'farmoor_fallback.json'
UP = ('0190TH', '0569TH', '0680TH', '1080TH')
DOWN = ('SuttonC', 'CherwellOx', 'Wheatley')
GROUPS = {'both': UP + DOWN, 'up': UP, 'down': DOWN}      # best first
LAGS = {'up': (0, 12, 24, 48), 'down': (0, 12, 24)}
HOLD_H = 6                                                # a gauge silent for longer is out
ANCHOR_DAYS = 7.0
RANGE = (0.3, 400.0)                                      # m3/s


def features(levels: pd.DataFrame, flows: pd.DataFrame, group: str) -> Optional[pd.DataFrame]:
    """Lagged readings on the frames' hourly index, or None if a gauge of the group is not there at all."""
    out = {}
    for g in GROUPS[group]:
        src, kind = (levels, 'up') if g in UP else (flows, 'down')
        if src is None or g not in src:
            return None
        s = src[g].astype(float)
        s = s.interpolate(limit=HOLD_H, limit_area='inside').ffill(limit=HOLD_H).rolling(3, min_periods=1).mean()
        if kind == 'down':
            s = np.log(s.clip(lower=0.1))
        for k in LAGS[kind]:
            out[f'{g}_{k}'] = s.shift(k)
    return pd.DataFrame(out)


def design(X: pd.DataFrame, knots: Dict[str, list]) -> np.ndarray:
    cols = []
    for c in X:
        v = X[c].to_numpy(float)
        cols.append(v)
        cols += [np.clip(v - k, 0, None) for k in knots.get(c, [])]
    return np.stack(cols, 1)


def fit(levels: pd.DataFrame, flows: pd.DataFrame, farmoor: pd.Series, mask: np.ndarray, alpha: float = 100.0) -> dict:
    out = {}
    y = np.log(farmoor.clip(lower=RANGE[0]))
    for group in GROUPS:
        X = features(levels, flows, group)
        knots = {c: np.unique(np.nanquantile(X[c][mask], [.2, .4, .6, .8, .95])).tolist()
                 for c in X if c.endswith(('_0', '_24'))}
        Z = design(X, knots)
        ok = mask & np.isfinite(Z).all(1) & y.notna().to_numpy()
        mu, sd, b = Z[ok].mean(0), Z[ok].std(0) + 1e-9, float(y[ok].mean())
        z = (Z[ok] - mu) / sd
        w = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y[ok].to_numpy() - b))
        out[group] = {'cols': list(X.columns), 'knots': knots, 'coef': (w / sd).tolist(),
                      'intercept': b - float((mu / sd) @ w), 'hours': int(ok.sum())}
    return out


def raw_log_flow(levels, flows, params: dict, group: str) -> Optional[pd.Series]:
    X = features(levels, flows, group)
    if X is None:
        return None
    p = params[group]
    v = design(X[p['cols']], p['knots']) @ np.asarray(p['coef']) + p['intercept']
    return pd.Series(np.clip(v, *np.log(RANGE)), index=X.index)


def estimate(farmoor: pd.Series, levels: Optional[pd.DataFrame], flows: Optional[pd.DataFrame],
             params: dict) -> Tuple[Optional[pd.Series], Optional[str]]:
    """(hourly estimate after the last real reading, group used), or (None, None).

    Unlike the differentials' estimate it needs no last reading; without one it is not anchored."""
    last = farmoor.last_valid_index()
    for group in GROUPS:
        lf = raw_log_flow(levels, flows, params, group)
        if lf is None:
            continue
        lf = lf.reindex(farmoor.index).interpolate(limit_area='inside')
        if not np.isfinite(lf.iloc[-1]):
            continue
        if last is not None:
            hours = np.asarray((lf.index - last) / pd.Timedelta(hours=1), dtype=float)
            at = lf.loc[:last].iloc[-6:]                  # the last few hours together: single readings are noisy
            err = float((np.log(farmoor.loc[at.index].clip(lower=RANGE[0])) - at).mean())
            if np.isfinite(err):
                lf = lf + err * np.exp(-np.clip(hours, 0, None) / (24 * ANCHOR_DAYS))
            lf = lf.where(lf.index > last)
        return np.exp(lf).clip(*RANGE), group
    return None, None


def load(models_dir: Path) -> dict:
    return json.loads((Path(models_dir) / MAP_FILE).read_text())
