"""
The flow-network model, and its 50/50 mix with hybrid_srh, against hybrid_srh on the two periods neither
trained on (2023; Nov 2024 - Jan 2026), with the rain that fell.

    python train_flow_network.py fetch
    python train_flow_network.py train --name flow_held --skip 2022-12-20:2024-01-01 --end 2024-10-20
    python compare_flow_network.py --name flow_held

hybrid_srh's forecasts come from its error libraries (observed - forecast per start), so both are scored on
the same starts and readings. Note those runs were fed the Grimsbury gauge's ~8x over-reading of Nov-Dec 2024;
EXPERIMENTS.md gives the comparison with that gauge corrected for both. Ranges: 90%, resampling whole weeks.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flag_predictor.models import flow_network as fn  # noqa: E402

LEADS = [(1, 24), (25, 72), (73, 168), (169, 240), (1, 240)]


def change(times: pd.DatetimeIndex, ref: np.ndarray, new: np.ndarray, n: int = 2000):
    iso = times.isocalendar()
    _, wk = np.unique(iso.year.to_numpy() * 100 + iso.week.to_numpy(), return_inverse=True)
    a, b = np.bincount(wk, np.nansum(ref, 1)), np.bincount(wk, np.nansum(new, 1))
    pick = np.random.default_rng(0).integers(0, len(a), (n, len(a)))
    lo, hi = np.percentile(b[pick].sum(1) / a[pick].sum(1) - 1, [5, 95])
    return 100 * (b.sum() / a.sum() - 1), 100 * lo, 100 * hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default='flow_held')
    ap.add_argument('--skip', action='append', default=['2022-12-20:2024-01-01'])
    ap.add_argument('--end', default='2024-10-20')
    args = ap.parse_args()
    models = [fn.load(p)[:2] for p in sorted((ROOT / 'models').glob(f'{args.name}_s*.pt'))]
    if not models:
        raise SystemExit(f'no models/{args.name}_s*.pt')
    # inputs over the whole record; curves and regressions fitted on the training hours only
    import train_flow_network as t
    rain, Q, levels, diff = t.assemble('2026-01-10')
    mask = t.training_mask(rain.index, args.end, args.skip)
    params = t.flow_inputs.fit(Q, levels, mask)
    data = fn.build_data(rain, t.flow_inputs.starting_flows(Q, levels, params), None, diff,
                         t.flow_inputs.fill(Q['SuttonC'], 3)).set_curves(fit_mask=mask)
    pos = pd.Series(np.arange(len(data.index)), index=data.index)
    for s in ('isis', 'godstow', 'wallingford'):
        j = fn.STRETCHES.index(s)
        z = np.load(ROOT / 'models' / f'error_library_hybrid_srh_{s}.npz')
        t0 = pd.to_datetime(z['t0'].astype('int64'), unit='s', utc=True)
        k = pos.reindex(t0).to_numpy()
        ok = np.isfinite(k)
        t0, k, resid = t0[ok], k[ok].astype(int), z['residuals'][ok].astype(float)
        ok = k + 241 < len(data.index)
        t0, k, resid = t0[ok], k[ok], resid[ok]
        obs = data.d[k[:, None] + np.arange(1, 241)[None], j].astype(float)
        srh = obs - resid
        net = fn.predict(models, data, k)[:, 1:, j]
        for name, m in (('2023', t0 < pd.Timestamp('2024-01-01', tz='UTC')), ('Nov 2024 - Jan 2026', t0 >= pd.Timestamp('2024-01-01', tz='UTC'))):
            m = np.asarray(m)
            for label, p in (('network alone', net), ('mix', 0.5 * net + 0.5 * srh)):
                cells = []
                for a, b in LEADS:
                    e0, e1 = (np.abs(x - obs)[m, a - 1:b] for x in (srh, p))
                    both = np.isfinite(e0) & np.isfinite(e1)
                    c, lo, hi = change(t0[m], np.where(both, e0, np.nan), np.where(both, e1, np.nan))
                    cells.append(f'{a}-{b} h {c:+.0f}% [{lo:+.0f}, {hi:+.0f}]')
                print(f'{s:12s}{name:22s}{label:15s}' + '  '.join(cells), flush=True)


if __name__ == '__main__':
    main()
