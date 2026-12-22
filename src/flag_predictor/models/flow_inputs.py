"""
The flow each tributary starts from in the flow-network model (flow_network.py), the same way for
training and live runs.

Only gauges with a live feed are used, because the EA's qualified flows can stop for weeks (every one
of them stopped on 15 Nov 2026):

  thames     Farmoor flow
  cherwell   Cherwell at Oxford (Botanic Gardens) flow; if missing, estimated from the Ray at Islip and Farmoor
  thame      Thame at Wheatley flow; if missing, from the Ock
  ock        from the river level at Abingdon (flow follows it to 0.4%)
  evenlode   no live flow gauge: estimated from the level at Shipton and the flows of the Windrush at
             Worsham, the Ray at Islip and the Thames at Farmoor

The estimates are small regressions fitted on the training years and kept in models/flow_inputs.json.
Before levels start (Feb 2018) training uses the measured Evenlode and Ock flows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

# flow column -> EA flood-monitoring measure (15 min, current to about half an hour)
LIVE_FLOWS = {
    'Farmoor': '1100TH-flow--Mean-15_min-m3_s',
    'CherwellOx': '1490TH-flow--Mean-15_min-m3_s',
    'SuttonC': '1800TH-flow-water-i-15_min-m3_s',
    'Wheatley': '1980TH-flow--Mean-15_min-m3_s',
    'Islip': '1489TH-flow--i-15_min-m3_s',
    'Worsham': '1080TH-flow-water-Mean-15_min-m3_s',
}
LEVELS = {'evenlode': '1238TH', 'ock': '1790TH'}       # Shipton, Abingdon
LEVELS_FROM = '2018-02-01'
SHIPTON_ZERO = 1.2       # m, about the stage of no flow at Shipton


def fill(s: pd.Series, hours: int = 6) -> pd.Series:
    """Bridge short gaps; hold the last reading this long at the end."""
    return s.interpolate(limit=hours, limit_area='inside').ffill(limit=hours)


def _log(s: pd.Series, lo: float = 0.05) -> pd.Series:
    return np.log(s.clip(lower=lo))


def _evenlode_x(Q: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    stage = np.log((fill(L[LEVELS['evenlode']]) - SHIPTON_ZERO).clip(lower=0.02))
    cols = [stage.shift(k) for k in (6, 12, 24)]
    cols += [_log(fill(Q['Worsham'])), _log(fill(Q['Farmoor']), 0.5), _log(fill(Q['Islip'])),
             _log(fill(Q['Worsham']).shift(24))]
    return pd.concat(cols, axis=1).set_axis(['stage6', 'stage12', 'stage24', 'worsham', 'farmoor', 'islip', 'worsham24'], axis=1)


def _cherwell_x(Q: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([_log(fill(Q['Islip'])), _log(fill(Q['Farmoor']), 0.5)], axis=1).set_axis(['islip', 'farmoor'], axis=1)


def _ridge(X: pd.DataFrame, y: pd.Series, mask: np.ndarray, alpha: float = 1.0) -> dict:
    m = np.asarray(X.notna().all(axis=1) & y.notna()) & mask
    x, t = X[m].to_numpy(float), y[m].to_numpy(float)
    mu, sd = x.mean(0), x.std(0)
    z = (x - mu) / sd
    w = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (t - t.mean()))
    return {'cols': list(X.columns), 'coef': (w / sd).tolist(), 'intercept': float(t.mean() - (mu / sd) @ w),
            'n': int(m.sum()), 'mean_abs_log_error': float(np.mean(np.abs(x @ (w / sd) + t.mean() - (mu / sd) @ w - t)))}


def _apply(X: pd.DataFrame, p: dict) -> pd.Series:
    return np.exp(X[p['cols']] @ np.asarray(p['coef']) + p['intercept'])


def fit(Q: pd.DataFrame, L: pd.DataFrame, mask: np.ndarray) -> Dict[str, dict]:
    """Q: hourly flows with the qualified Cassington and Ock too; L: hourly levels; mask: hours to fit on."""
    from sklearn.isotonic import IsotonicRegression
    out = {'evenlode': _ridge(_evenlode_x(Q, L), _log(Q['Cassington']), mask),
           'cherwell': _ridge(_cherwell_x(Q), _log(Q['CherwellOx'], 0.1), mask)}
    x, y = L[LEVELS['ock']], _log(Q['Ock'])
    m = np.asarray(x.notna() & y.notna()) & mask
    ir = IsotonicRegression(out_of_bounds='clip').fit(x[m], y[m])
    knots = np.unique(np.quantile(x[m], np.linspace(0, 1, 60)))
    out['ock'] = {'stage': knots.tolist(), 'log_flow': ir.predict(knots).tolist()}
    r = (_log(Q['Wheatley']) - y)[m]
    out['thame_over_ock'] = float(np.exp(np.nanmedian(r)))
    return out


def starting_flows(Q: pd.DataFrame, L: pd.DataFrame, params: Dict[str, dict]) -> pd.DataFrame:
    """Hourly flow (m3/s) of every tributary on Q's index."""
    idx = Q.index
    ev = _apply(_evenlode_x(Q, L), params['evenlode'])
    stage = fill(L[LEVELS['ock']])
    ock = pd.Series(np.exp(np.interp(stage, params['ock']['stage'], params['ock']['log_flow'])), index=idx).where(stage.notna())
    if 'Cassington' in Q and 'Ock' in Q:             # training: measured flows before the levels start
        early = idx < pd.Timestamp(LEVELS_FROM, tz='UTC')
        ev = ev.where(~early, fill(Q['Cassington'])).fillna(fill(Q['Cassington']))
        ock = ock.where(~early, fill(Q['Ock'])).fillna(fill(Q['Ock']))
    thames = fill(Q['Farmoor'].clip(lower=0.3), 12)
    ev = ev.fillna(thames * 0.25)                    # Shipton, Worsham or Islip down: the usual share of Farmoor
    ch = fill(Q['CherwellOx'].clip(lower=0.1)).fillna(_apply(_cherwell_x(Q), params['cherwell'])).fillna(thames * 0.4)
    k = params['thame_over_ock']
    thame = fill(Q['Wheatley']).fillna(ock * k)
    ock = ock.fillna(thame / k)
    return pd.DataFrame({'thames': thames, 'evenlode': ev, 'cherwell': ch, 'ock': ock, 'thame': thame}, index=idx)


def save(params: Dict[str, dict], path: Path) -> None:
    Path(path).write_text(json.dumps(params, indent=1))


def load(path: Path) -> Dict[str, dict]:
    return json.loads(Path(path).read_text())


# ---- live ----

def fetch_live_flows(days: float = 28, timeout: float = 30) -> pd.DataFrame:
    """Recent hourly flows for LIVE_FLOWS; a gauge that fails is left out."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    since = (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=days)).floor('h').strftime('%Y-%m-%dT%H:%M:%SZ')

    def one(item):
        name, measure = item
        url = f'https://environment.data.gov.uk/flood-monitoring/id/measures/{measure}/readings.json'
        for attempt in range(2):
            try:
                r = requests.get(url, params={'since': since, '_limit': 10000}, timeout=timeout)
                r.raise_for_status()
                v = {pd.Timestamp(x['dateTime']): x['value'] for x in r.json().get('items', [])
                     if isinstance(x.get('value'), (int, float))}
                if v:
                    return name, pd.Series(v, dtype=float).sort_index().resample('1h').mean()
            except Exception as exc:
                print(f'  [flow network] {name} flow, try {attempt + 1}: {type(exc).__name__}: {exc}')
        return name, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        got = dict(pool.map(one, LIVE_FLOWS.items()))
    return pd.DataFrame({k: v for k, v in got.items() if v is not None})
