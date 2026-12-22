"""
Live forecasts with ``hybrid_flow``: the flow-network model (models/flow_network.py) averaged 50/50 with
hybrid_srh26, the main page's model retrained to Dec 2026, rain member by rain member.

It runs after every stretch's main forecast (like the shared catchment trial), because it needs all three
stretches' differentials, and uses the same rain members.

Two things have a longer memory than the live frame: how wet the ground is, and where the river has sat at
each flow over the last two months. They are carried in data/live/flow_network_state.json (updated once
a day to two days ago, so that late gauge readings are in), and stepped forward to now on every run.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..models import flow_inputs, flow_network as fn

TAG = 'hybrid_flow'
COPIES = [f'flow_net_s{i}' for i in range(5)]
MIX = 0.5                          # share of the flow network; the rest is the retrained main model
INPUTS_FILE = 'flow_net_inputs.json'
STATE_FILE = Path('data') / 'live' / 'flow_network_state.json'
FLOWS_FILE = Path('data') / 'live' / 'flows_recent.csv'
HISTORY_DAYS = 45
STATE_LAG_H = 48
MAX_STATE_AGE_DAYS = 40
# The saved flows are at most a run or two old, so only the last days are asked for, and a slow feed is not waited for.
FETCH_DAYS, FETCH_TIMEOUT_S = 3, 12
_cache: Dict[str, object] = {}


# ---------------------------------------------------------------------------
# Long-memory state
# ---------------------------------------------------------------------------

def read_state(path: Path) -> dict:
    s = json.loads(Path(path).read_text())
    return {'time': pd.Timestamp(s['time']),
            'wet': (np.array(s['wet']), np.array(s['slow'])),
            'recent': [(np.array(r['num']), np.array(r['den']), int(r['phase'])) for r in s['recent']]}


def write_state(path: Path, time: pd.Timestamp, wet, recent) -> None:
    out = {'time': time.isoformat(), 'wet': np.round(wet[0], 6).tolist(), 'slow': np.round(wet[1], 5).tolist(),
           'recent': [{'num': np.round(n, 6).tolist(), 'den': np.round(d, 5).tolist(), 'phase': int(p)} for n, d, p in recent]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out))


def advance(state: dict, data: fn.NetData, rain: np.ndarray, base: np.ndarray, until: pd.Timestamp):
    """(wet, recent, last row's wetness, last row's recent offsets) after stepping the state to ``until``.
    rain: (T, N) tributary rain on data.index."""
    idx = data.index
    i0 = int(idx.searchsorted(state['time'], side='right'))
    i1 = int(idx.searchsorted(until, side='right'))
    wet, slow = state['wet']
    season = fn.season_phase(idx[i0:i1])
    row = fn.wetness_index(rain[i0:i1], season, (wet, slow))
    last = row[-1] if len(row) else np.concatenate([wet.T, slow[:, None]], 1)
    z, d = data.log_flow(), data.d.astype(float)
    offs, rec = [], []
    for j in range(len(fn.STRETCHES)):
        o, r = fn.recent_offsets(z[i0:i1, j], d[i0:i1, j], base[j], state['recent'][j], keep=False)
        offs.append(o)
        rec.append(r)
    return (last[:, :-1].T.astype(float), last[:, -1].astype(float)), rec, last, np.stack(offs)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _saved_flows(project_root: Path) -> pd.DataFrame:
    path = Path(project_root) / FLOWS_FILE
    if not path.exists():
        return pd.DataFrame()
    saved = pd.read_csv(path, index_col=0, parse_dates=True)
    saved.index = saved.index.tz_localize('UTC') if saved.index.tz is None else saved.index
    return saved


def _fetch_flows(project_root: Path) -> pd.DataFrame:
    """The live flows since shortly before the saved ones end (every gauge's: one that dropped out is caught up)."""
    saved = _saved_flows(project_root)
    ends = [saved[c].last_valid_index() if c in saved else None for c in flow_inputs.LIVE_FLOWS]
    if any(e is None for e in ends):
        return flow_inputs.fetch_live_flows()
    behind = (pd.Timestamp.now(tz='UTC') - min(ends)) / pd.Timedelta(days=1)
    return flow_inputs.fetch_live_flows(days=float(np.clip(behind + 1, FETCH_DAYS, 28)), timeout=FETCH_TIMEOUT_S)


def prefetch(project_root: Path) -> None:
    """Start fetching the flows in the background, while the main forecasts run."""
    from concurrent.futures import ThreadPoolExecutor
    if 'flows' not in _cache and 'fetching' not in _cache:
        pool = ThreadPoolExecutor(1)
        _cache['fetching'] = pool.submit(_fetch_flows, project_root)
        pool.shutdown(wait=False)


def live_flows(grid: pd.DatetimeIndex, frame: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    """Hourly flows on ``grid``: the live feeds over what earlier runs saved; Farmoor as the main model has it."""
    key = 'flows'
    if key not in _cache:
        path = Path(project_root) / FLOWS_FILE
        saved = _saved_flows(project_root)
        prefetch(project_root)
        live = _cache.pop('fetching').result()
        q = live.combine_first(saved) if len(live) else saved
        if not len(q):
            raise RuntimeError('no upstream flows')
        try:
            keep = q[q.index >= q.index[-1] - pd.Timedelta(days=HISTORY_DAYS + 15)].round(3)
            path.parent.mkdir(parents=True, exist_ok=True)
            keep.rename_axis('time').to_csv(path)
        except OSError as exc:
            print(f'  [flow network] could not save recent flows ({exc})')
        _cache[key] = q
    q = _cache[key].reindex(index=grid, columns=list(flow_inputs.LIVE_FLOWS))
    if 'flow_m3s_Farmoor' in frame:
        q['Farmoor'] = frame['flow_m3s_Farmoor'].reindex(grid).combine_first(q['Farmoor'])
    return q


def live_levels(grid: pd.DatetimeIndex, project_root: Path) -> pd.DataFrame:
    if 'levels' not in _cache:
        from ..models import extra_inputs
        from ..models.extra_inputs import load_upstream_history
        lv, hist = extra_inputs.live_levels(), load_upstream_history(project_root)
        _cache['levels'] = lv.combine_first(hist) if len(lv) else hist
    return _cache['levels'].reindex(index=grid, columns=list(flow_inputs.LEVELS.values()))


def build(location: str, frame: pd.DataFrame, registered: Dict[str, pd.DataFrame], gauge_rain: pd.DataFrame,
          flows: pd.DataFrame, levels: pd.DataFrame, params: dict, state: Optional[dict], base: np.ndarray):
    """The model's inputs at the frame's last hour, plus the rain on each tributary. All frames hourly, UTC."""
    grid = gauge_rain.index
    t0 = grid[-1]
    diff = pd.DataFrame({s: (registered[s]['differential'].reindex(grid) if s in registered else np.nan)
                         for s in fn.STRETCHES}, index=grid)
    diff[location] = frame['differential'].reindex(grid)
    rain = fn.clean_gauges(gauge_rain)
    q = flow_inputs.starting_flows(flows, levels, params)
    data = fn.build_data(rain, q, None, diff, flows['SuttonC'] if 'SuttonC' in flows else None)
    data.base = np.asarray(base, float)
    nr = fn.node_rain(rain).to_numpy(float)
    if state is None or not (grid[0] - pd.Timedelta(hours=1) <= state['time'] <= t0):
        print('  [flow network] no usable long-memory state: started from an average one')
        state = {'time': grid[0] - pd.Timedelta(hours=1),
                 'wet': (np.full((2, len(fn.NODE_NAMES)), 0.6), np.zeros(len(fn.NODE_NAMES))),
                 'recent': [(np.zeros(len(fn.CURVE_KNOTS)), np.zeros(len(fn.CURVE_KNOTS)), 0) for _ in fn.STRETCHES]}
    wet, rec, row, offs = advance(state, data, nr, data.base, t0)
    k = len(grid) - 1
    c = {n: i for i, n in enumerate(data.cols)}
    data.X[k, :, c['wet80']], data.X[k, :, c['wet200']] = row[:, 0], row[:, 1]
    data.X[k, :, c['slow']] = np.log1p(row[:, 2])
    data.X[k, :, c['slow_vs_q']] = np.log1p(row[:, 2]) - np.log(data.q_now[k])
    data.recent = np.zeros((len(grid), len(fn.STRETCHES), len(fn.CURVE_KNOTS)), np.float32)
    data.recent[k] = offs
    return data, nr, state


def _models(models_dir: Path):
    if 'models' not in _cache:
        paths = [Path(models_dir) / f'{n}.pt' for n in COPIES]
        _cache['models'] = [fn.load(p) for p in paths if p.exists()]
        if not _cache['models']:
            raise FileNotFoundError('no flow-network models')
    return _cache['models']


def network_steps(data: fn.NetData, models: list, member_rain: np.ndarray) -> np.ndarray:
    """(M, 80, S) differential at every stretch, 3-hourly; member_rain (M, 80, N) mm per 3 h."""
    k, M = len(data.index) - 1, len(member_rain)
    fut = pd.date_range(data.index[-1] + pd.Timedelta(hours=1), periods=fn.HORIZON, freq='1h')
    season = torch.from_numpy(fn.season_phase(fut)[fn.STEP_H - 1::fn.STEP_H].astype(np.float32))[None].expand(M, -1)
    row = lambda a: torch.from_numpy(np.asarray(a, np.float32))[None].expand(M, *np.shape(a))   # noqa: E731
    tot = 0.0
    with torch.no_grad():
        for model, scaler, meta in models:
            if list(meta['cols']) != data.cols:
                raise ValueError('flow-network inputs differ from the ones it was trained with')
            c1 = data.crain[k + 1]
            d24 = np.where(np.isfinite(data.d24[k]), data.d24[k], np.nan_to_num(data.d[k]))
            D, _ = model(x=row(scaler(data.X[k:k + 1])[0]), rain=torch.from_numpy(member_rain.astype(np.float32)),
                         season=season, rain24=row(c1 - data.crain[k + 1 - 24]), rain168=row(c1 - data.crain[k + 1 - 168]),
                         q0=row(data.q_now[k]), reach0=row(data.reach[k]), ratio0=row(data.ratio[k]),
                         z24=row(data.reach24[k]), d0=row(np.nan_to_num(data.d[k])), d24=row(d24),
                         recent=row(data.base + data.recent[k]))
            tot = tot + D.numpy() / len(models)
    return tot


def stretch_paths(data: fn.NetData, steps: np.ndarray, location: str) -> np.ndarray:
    """(M, 241) hourly differential for this stretch, from its reading at t0."""
    j = fn.STRETCHES.index(location)
    if not np.isfinite(steps[:, :, j]).all():
        raise RuntimeError('flow network gave no forecast (a tributary has no flow at t0)')
    return fn.to_hourly(np.full(len(steps), float(data.d[-1, j])), steps[:, :, j])


def members_by_tributary(forecast_rain: pd.DataFrame, fut: pd.DatetimeIndex, n_members: int):
    """(names, (M, 80, N) mm per 3 h step on each tributary)."""
    from .hybrid_live import member_rain
    gauges = list(dict.fromkeys(g for n in fn.NODES.values() for g in n.gauges))
    names = [f'member_{i}' for i in range(n_members)]
    names = [m for m in names if any(f'{g}_{m}' in forecast_rain for g in gauges)]
    if not names:
        return [], np.empty((0, fn.N_STEP, len(fn.NODES)))
    r = member_rain(forecast_rain, gauges, fut, names)                                 # (M, G, H)
    ok = np.isfinite(r)
    r0 = np.where(ok, r, 0.0)
    overall = r0.sum(1) / ok.sum(1)
    out = []
    for spec in fn.NODES.values():                      # as node_rain: the mean of its gauges that are there, else of all
        g = [gauges.index(x) for x in spec.gauges]
        n = ok[:, g].sum(1)
        out.append(np.where(n > 0, r0[:, g].sum(1) / np.maximum(n, 1), overall))
    hourly = np.stack(out, -1)                                                         # (M, H, N)
    return names, hourly.reshape(len(names), fn.N_STEP, fn.STEP_H, -1).sum(2)


# ---------------------------------------------------------------------------
# The live forecast
# ---------------------------------------------------------------------------

def forecast(location: str, frame: pd.DataFrame, registered: Dict[str, pd.DataFrame], forecast_rain: pd.DataFrame,
             n_members: int, project_root: Path, models_dir: Path, main_members: pd.DataFrame) -> pd.DataFrame:
    """(241, M) differential paths, t0 first: the mix, for the members ``main_members`` has."""
    t0 = frame.index[-1]
    if not np.isfinite(float(frame['differential'].iloc[-1])):
        raise ValueError(f'no differential at t0 for {location}')
    if main_members.index[0] != t0:
        raise ValueError(f'the main forecast starts at {main_members.index[0]}, this one at {t0}')
    models = _models(models_dir)
    names, mr = members_by_tributary(forecast_rain, pd.date_range(t0 + pd.Timedelta(hours=1), periods=fn.HORIZON, freq='1h'),
                                     n_members)
    names, mr = zip(*[(n, r) for n, r in zip(names, mr) if n in main_members.columns])
    data, steps = _run(location, frame, registered, np.stack(mr), project_root, models_dir, models)
    net = stretch_paths(data, steps, location)
    print(f"  [flow network] {location}: {len(models)} copies; flows now "
          + ', '.join(f'{n} {v:.1f}' for n, v in zip(fn.NODE_NAMES, data.q_now[-1])) + ' m³/s; 10-day median '
          + f"{np.median(net[:, -1]):.2f} m against {np.median(main_members.iloc[-1]):.2f} m from the reservoir hybrid")
    out = MIX * net.T + (1 - MIX) * main_members[list(names)].to_numpy()
    return pd.DataFrame(out, index=main_members.index, columns=list(names))


def _run(location: str, frame: pd.DataFrame, registered: Dict[str, pd.DataFrame], mr: np.ndarray, project_root: Path,
         models_dir: Path, models: list):
    """(inputs, every stretch's paths). The network does all three stretches at once, so the run is kept and used
    again for the next stretch as long as everything it was given is the same."""
    from .hybrid_live import checked_rain
    t0 = frame.index[-1]
    grid = pd.date_range(t0 - pd.Timedelta(days=HISTORY_DAYS), t0, freq='1h')
    seen = {s: (frame if s == location else registered.get(s)) for s in fn.STRETCHES}
    given = [None if f is None else f['differential'].reindex(grid).to_numpy(float) for f in seen.values()]
    given += [frame['flow_m3s_Farmoor'].reindex(grid).to_numpy(float) if 'flow_m3s_Farmoor' in frame else None, mr]
    last = _cache.get('run')
    if last is not None and last[0] == t0 and len(last[1]) == len(given) and all(
            (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b, equal_nan=True))
            for a, b in zip(last[1], given)):
        return last[2]
    base = models[0][2]['base'].numpy()
    params = flow_inputs.load(Path(models_dir) / INPUTS_FILE)
    rain = checked_rain(grid, project_root)
    path = Path(project_root) / STATE_FILE
    state = read_state(path) if path.exists() else None
    data, nr, used = build(location, frame, registered, rain, live_flows(grid, frame, project_root),
                           live_levels(grid, project_root), params, state, base)
    steps = network_steps(data, models, mr)
    _cache['run'] = (t0, given, (data, steps))
    # Move the stored state on once a day, from a run that has all three stretches.
    until = t0.floor('D') - pd.Timedelta(hours=STATE_LAG_H)
    if state is not None and until > state['time'] and all(s in registered for s in fn.STRETCHES):
        wet, rec, _, _ = advance(used, data, nr, data.base, until)
        write_state(path, until, wet, rec)
    return data, steps
