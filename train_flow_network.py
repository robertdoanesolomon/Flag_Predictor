"""
Train the flow-network model (src/flag_predictor/models/flow_network.py) from scratch.

    python train_flow_network.py fetch                       # EA rain and flows since 2000 -> data/flow_network/ (~3 GB of requests, 30-60 min)
    python train_flow_network.py train --end 2026-12-10      # 5 copies -> models/flow_net_s*.pt (about 3 min each on 2 cores), and
                                                             # data/live/flow_network_state.json for the live runs
    python train_flow_network.py fit-farmoor             # stand-in for Farmoor flow -> models/farmoor_fallback.json
    python train_flow_network.py retrain-main --end 2026-12-10   # hybrid_srh again on the newer data, for the other half of
                                                             # hybrid_flow -> models/redesign_hybrid_srh26*.pt (about 6 min a copy
                                                             # and stretch on one core)

``--end``: last forecast start used for training (its ten days must have been observed). ``--skip A:B`` leaves
a period out (e.g. 2022-12-20:2024-01-01 to hold out 2023). Without --skip every season counts the same.
"""
from __future__ import annotations

import argparse
import gzip
import io
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flag_predictor.models import flow_inputs, flow_network as fn  # noqa: E402

RAW = ROOT / 'data' / 'flow_network'          # gitignored
API = 'https://environment.data.gov.uk/hydrology/id/measures'
FLOW_IDS = {
    'Farmoor': '6b80bd1c-6c19-4c26-875d-108bf8ef1a84', 'Cassington': '8afc6e20-b0bd-4b79-bf65-345dac8cafee_1290TH',
    'CherwellOx': '839866a2-80ca-42a8-a695-8e6d6b165fa6', 'SuttonC': 'b0713e87-cab3-46e4-bfb3-f0bbb91cedf6',
    'Wheatley': 'b86817d4-c71b-4bd4-ab64-4982bf812b12', 'Islip': '34e23121-3c10-454d-80dc-45d824b9e2cf',
    'Worsham': 'bed0ef93-6faa-4f98-af56-bfb3fed3ed61', 'Ock': 'c257f8de-5cf1-4c1f-9b46-deea2006d745',
}
# Cassington disagrees with every gauge around it over this spell (by up to a factor of two each way).
FAULTY_FLOWS = [('Cassington', '2022-12-01', '2024-02-29')]


def fetch() -> None:
    import requests
    from flag_predictor.data.download_rainfall import RAINFALL_HYDROLOGY_MEASURES as RAIN
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = []
    for y in range(2000, pd.Timestamp.now().year + 1, 2):
        span = f'_limit=200000&min-date={y - 1}-12-31&max-date={y + 2}-01-02'     # overlap: the ends are left out by the API
        jobs += [(f'rain_{n}_{y}', f'{API}/{g}-rainfall-t-900-mm-qualified/readings.csv?{span}') for n, g in RAIN.items()]
        jobs += [(f'flow_{n}_{y}', f'{API}/{g}-flow-i-900-m3s-qualified/readings.csv?{span}') for n, g in FLOW_IDS.items()]

    def one(job):
        name, url = job
        path = RAW / f'{name}.csv.gz'
        if path.exists() and int(name[-4:]) < pd.Timestamp.now().year - 1:
            return
        for k in range(10):
            try:
                r = requests.get(url, timeout=300)
                if r.status_code == 200:
                    path.write_bytes(gzip.compress(r.content, 3))
                    return
            except requests.RequestException:
                pass
            time.sleep(6 + 4 * k)              # the API limits how fast it can be asked
        print(f'FAILED {name}')

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, jobs))
    live = flow_inputs.fetch_live_flows()      # the qualified flows can stop weeks before today
    live.to_csv(RAW / f'live_{pd.Timestamp.now():%Y-%m-%d}.csv')
    print(f'{len(jobs)} files in {RAW}')


def _series(kind: str, name: str) -> pd.Series:
    parts = []
    for p in sorted(RAW.glob(f'{kind}_{name}_*.csv.gz')):
        raw = gzip.open(p).read()
        if len(raw) > 60:
            d = pd.read_csv(io.BytesIO(raw), usecols=['dateTime', 'value'])
            parts.append(pd.Series(pd.to_numeric(d['value'], errors='coerce').to_numpy(float),
                                   index=pd.to_datetime(d['dateTime'], utc=True)))
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()]


def differentials(grid: pd.DatetimeIndex) -> pd.DataFrame:
    """The three differentials, hourly: the training CSVs, then docs/archive/observed.json, with data/flow_network/
    differential_<stretch>.csv (time,d; from flags.jamesonlee.com) filling the months between if present."""
    import json
    from flag_predictor.config import get_location_config
    from flag_predictor.prediction.archive import observed_series
    from flag_predictor.processing.cleaning import _clean_differential
    obs = json.loads((ROOT / 'docs' / 'archive' / 'observed.json').read_text())
    out = {}
    for s in fn.STRETCHES:
        cfg = get_location_config(s)
        h = pd.read_csv(ROOT / cfg.historical_data_file)
        a = pd.Series(pd.to_numeric(h[cfg.differential_column], errors='coerce').to_numpy(),
                      index=pd.to_datetime(h['timestamp'], utc=True))
        a = a[~a.index.duplicated()]
        parts = [a]
        extra = RAW / f'differential_{s}.csv'
        if extra.exists():
            b = pd.read_csv(extra, parse_dates=['time']).set_index('time')['d']
            parts.append(b[b.index > a.index[-1]])
        c = observed_series(obs.get(s))
        c.index = c.index.tz_localize('UTC')
        parts.append(c[c.index > max(p.index[-1] for p in parts)])
        d = pd.concat(parts).sort_index().resample('1h').mean().dropna().to_frame('differential')
        cut = pd.Timestamp('2026-01-20', tz='UTC')
        old = _clean_differential(d[d.index < cut], 'differential', cfg.min_differential, cfg.max_differential, False)
        new = _clean_differential(d[d.index >= cut], 'differential', -0.3, cfg.max_differential + 0.5, False)
        out[s] = pd.concat([old, new])['differential'].reindex(grid)
    return pd.DataFrame(out)


def assemble(end: str, refs=None):
    """(rain, flows, levels, differentials), hourly since 2000. refs: level gauges to bring up to date."""
    refs = list(refs or flow_inputs.LEVELS.values())
    from flag_predictor.data.download_rainfall import RAINFALL_HYDROLOGY_MEASURES as RAIN
    from flag_predictor.models.extra_inputs import HYDROLOGY_LEVEL, _fetch_hydrology_level, load_upstream_history
    last = min(pd.Timestamp.now('UTC').tz_localize(None).floor('h'), pd.Timestamp(end) + pd.Timedelta(days=11))
    grid = pd.date_range('2000-01-01', last, freq='1h').tz_localize('UTC')
    rain = pd.DataFrame({n.split('-')[0]: _series('rain', n).resample('1h').sum(min_count=1).clip(0, 50).reindex(grid)
                         for n in RAIN})
    Q = pd.DataFrame({n: _series('flow', n).resample('1h').mean().reindex(grid) for n in FLOW_IDS})
    saved = ROOT / 'data' / 'live' / 'farmoor_flow_recent.csv'
    recent = sorted(RAW.glob('live_*.csv'))
    if saved.exists():
        f = pd.read_csv(saved, index_col=0, parse_dates=True)['flow_m3s_Farmoor']
        f.index = f.index.tz_localize('UTC')
        Q['Farmoor'] = Q['Farmoor'].combine_first(f).reindex(grid)
    for p in recent:
        v = pd.read_csv(p, index_col=0, parse_dates=True)
        Q = Q.combine_first(v.reindex(grid)[[c for c in v.columns if c in Q]])
    for name, a, b in FAULTY_FLOWS:
        Q.loc[a:b, name] = np.nan
    levels = load_upstream_history(ROOT)
    for ref in refs:
        since = str((levels[ref].last_valid_index() - pd.Timedelta(days=2)).date())
        levels = levels.reindex(grid.union(levels.index))
        for k in range(8):                         # the API limits how fast it can be asked
            try:
                new = _fetch_hydrology_level(ref, since).resample('1h').mean()
                levels[ref] = levels[ref].combine_first(new.reindex(levels.index))
                break
            except Exception as exc:
                if k == 7:
                    raise RuntimeError(f'level {ref} could not be brought up to date') from exc
                time.sleep(5 + 5 * k)
    assert set(refs) <= set(HYDROLOGY_LEVEL)
    return fn.clean_gauges(rain), Q, levels.reindex(grid), differentials(grid)


def training_mask(index: pd.DatetimeIndex, end: str, skips) -> np.ndarray:
    m = np.asarray((index >= pd.Timestamp('2001-01-01', tz='UTC')) & (index <= pd.Timestamp(end, tz='UTC')))
    for s in skips:
        a, b = s.split(':')
        m &= ~np.asarray((index >= pd.Timestamp(a, tz='UTC')) & (index < pd.Timestamp(b, tz='UTC')))
    return m


def make_data(end: str, skips):
    rain, Q, levels, diff = assemble(end)
    mask = training_mask(rain.index, end, skips)
    params = flow_inputs.fit(Q, levels, mask)
    q_now = flow_inputs.starting_flows(Q, levels, params)
    q_obs = pd.DataFrame({n: Q[fn.NODES[n].flow] for n in fn.NODE_NAMES})
    data = fn.build_data(rain, q_now, q_obs, diff, flow_inputs.fill(Q['SuttonC'], 3)).set_curves(fit_mask=mask)
    return data, mask, params, rain


def write_live_state(data: fn.NetData, rain: pd.DataFrame, path: Path) -> None:
    from flag_predictor.prediction.flow_live import STATE_LAG_H, write_state
    ok = np.isfinite(data.d).any(1)
    k = int(np.flatnonzero(ok)[-1]) - STATE_LAG_H
    nr, z, d = fn.node_rain(rain).to_numpy(float), data.log_flow(), data.d.astype(float)
    row = fn.wetness_index(nr[:k + 1], data.season[:k + 1].astype(float))[-1].astype(float)
    recent = [fn.recent_offsets(z[:k + 1, j], d[:k + 1, j], data.base[j], keep=False)[1] for j in range(len(fn.STRETCHES))]
    write_state(path, data.index[k], (row[:, :-1].T, row[:, -1]), recent)
    print(f'state at {data.index[k]} -> {path}')


def retrain_main(end: str, copies: int, name: str = 'hybrid_srh26') -> None:
    """hybrid_srh's own recipe (train_extra_models.py --inputs soil_rise_han; 2023 still picks the epoch) with every
    forecast start up to ``end``. The Isis differential gets the live input offset from Apr 2025 on, as it does live.
    Soil moisture: the repo's history, plus data/flow_network/cosmos.csv (COSMOS-UK download, Chimney Meadows) if there."""
    from flag_predictor.config import model_input_offset
    from flag_predictor.models import extra_inputs as ei, physics_data as pd_
    from flag_predictor.models.physics_train import save_candidate, train_candidate
    from flag_predictor.prediction.hybrid_live import TRAINING_GAUGES
    rain, Q, levels, diff = assemble(end, ei.UPSTREAM)
    soil = ei.load_soil_history(ROOT)
    if (RAW / 'cosmos.csv').exists():
        soil = ei.parse_cosmos_csv((RAW / 'cosmos.csv').read_text()).combine_first(soil)
    pd_.TRAIN_END, cols = end, ei.INPUT_SETS['soil_rise_han']
    for loc in fn.STRETCHES:
        d = diff[loc].copy()
        d[d.index >= pd.Timestamp('2025-04-01', tz='UTC')] += model_input_offset(loc)
        g = d.index[d.index >= d.first_valid_index() - pd.Timedelta(days=60)]
        frame = pd.concat([d.reindex(g).rename('differential'), rain.reindex(g)[TRAINING_GAUGES[loc]]], axis=1)
        frame['flow_m3s_Farmoor'] = Q['Farmoor'].reindex(g)
        data = pd_.build_location_data(loc, frame)
        extra = ei.extra_feature_frame(data.index, levels, soil)[cols].to_numpy(np.float32)
        data.enc, data.enc_cols = np.concatenate([data.enc, extra], 1), list(data.enc_cols) + cols
        for i in range(copies):
            t = time.time()
            model, scaler, cfg, hist = train_candidate(
                'hybrid', data, {'per_sample_params': True, 'smooth_rating': True, 'seed': i}, verbose=False)
            save_candidate(model, scaler, cfg, hist, 'hybrid', name if i == 0 else f'{name}_s{i}', loc, data, ROOT / 'models')
            print(f'{name} {loc} copy {i}: {(time.time() - t) / 60:.1f} min', flush=True)


def fit_farmoor(end: str) -> None:
    """The stand-in for Farmoor flow while its gauge is offline (prediction/farmoor_fallback.py)."""
    import json
    from flag_predictor.prediction import farmoor_fallback as ff
    _, Q, levels, _ = assemble(end, list(ff.UP))
    keep = Q.index >= pd.Timestamp('2018-03-01', tz='UTC')
    p = ff.fit(levels[keep], Q[keep], Q['Farmoor'][keep], np.asarray(Q.index[keep] <= pd.Timestamp(end, tz='UTC')))
    (ROOT / 'models' / ff.MAP_FILE).write_text(json.dumps(p))
    print({g: v['hours'] for g, v in p.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['fetch', 'train', 'retrain-main', 'fit-farmoor'])
    ap.add_argument('--end', default=str((pd.Timestamp.now() - pd.Timedelta(days=11)).date()))
    ap.add_argument('--skip', action='append', default=[])
    ap.add_argument('--copies', type=int, default=5)
    ap.add_argument('--name', default='flow_net')
    args = ap.parse_args()
    if args.what == 'fetch':
        return fetch()
    if args.what == 'fit-farmoor':
        return fit_farmoor(args.end)
    if args.what == 'retrain-main':
        return retrain_main(args.end, args.copies)
    data, mask, params, rain = make_data(args.end, args.skip)
    print({k: round(v['mean_abs_log_error'], 3) for k, v in params.items() if isinstance(v, dict) and 'coef' in v})
    for i in range(args.copies):
        t = time.time()
        model, scaler, cfg, hist = fn.train(data, mask, {'seed': i})
        fn.save(model, scaler, cfg, data, ROOT / 'models' / f'{args.name}_s{i}.pt', args.end)
        print(f'{args.name}_s{i}: {(time.time() - t) / 60:.1f} min', flush=True)
    if args.name == 'flow_net' and not args.skip:
        from flag_predictor.prediction.flow_live import INPUTS_FILE, STATE_FILE
        flow_inputs.save(params, ROOT / 'models' / INPUTS_FILE)
        write_live_state(data, rain, ROOT / STATE_FILE)


if __name__ == '__main__':
    main()
