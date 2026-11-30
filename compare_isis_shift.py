"""
Isis: do the extra inputs (soil moisture, upstream gauges) only lose because of the spring-2025 gauge shift?

The soil-upstream experiment (Oct 2026) found every extra-input version worse at the Isis, from one copy each,
on 2023 + Nov 2024 - Jan 2026. The Isis differential reads ~4.5-6 cm low from spring 2025, which was only found
later (config.MODEL_INPUT_OFFSET). Soil moisture is an absolute wetness, independent of the gauge, so a model that
uses it would forecast a higher river than the low-reading gauge records after the shift.

Five copies each, rain that fell, starts every 6 h, scored separately on
  2023 (validation year), Nov 2024 - Mar 2025 (test, before the shift), May 2025 - Jan 2026 (test, after it),
and after the shift both as measured and with the +4.5 cm model input offset that main now uses (differential
raised inside the model, paths lowered again; the target stays as measured).

Sets: main (hybrid_c1_ps), hybrid_srh (soil + 9 gauges, the Godstow preview model), hybrid_rh (9 gauges, no soil).

    python compare_isis_shift.py   -> figures/eval/isis_shift_comparison.json
"""
from __future__ import annotations

import copy
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from build_error_library import predict_hybrid, start_positions  # noqa: E402
from flag_predictor.config import model_input_offset  # noqa: E402
from flag_predictor.evaluation import load_merged  # noqa: E402
from flag_predictor.models.extra_inputs import INPUT_SETS, history_extra  # noqa: E402
from flag_predictor.models.physics_data import HORIZON, build_location_data, load_location_data  # noqa: E402
from flag_predictor.prediction.hybrid_live import HYBRID_MODELS  # noqa: E402

LOC = 'isis'
OFF = model_input_offset(LOC)
SETS = {'main': (None, 'none'), 'srh (soil + 9 gauges)': ('hybrid_srh', 'soil_rise_han'),
        'rh (9 gauges, no soil)': ('hybrid_rh', 'rise_han')}
BUCKETS = {'1-24h': (0, 24), '25-72h': (24, 72), '73-168h': (72, 168), '169-240h': (168, 240)}
RISE_M = 0.10       # "rise" starts: the river goes up at least this much in the next 72 h


def with_extra(data, inputs: str):
    cols = INPUT_SETS[inputs]
    if not cols:
        return data
    d = copy.copy(data)
    extra = history_extra(data.index, ROOT)[cols].to_numpy(dtype=np.float32)
    d.enc = np.concatenate([data.enc, extra], axis=1)
    d.enc_cols = list(data.enc_cols) + cols
    return d


def names(tag):
    if tag is None:
        return list(HYBRID_MODELS)
    out = [tag] + [f'{tag}_s{i}' for i in range(1, 5)]
    return [n for n in out if (ROOT / 'models' / f'redesign_{n}_{LOC}.pt').exists()]


def main() -> None:
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    raw = load_location_data(LOC, ROOT)
    merged = load_merged(LOC, ROOT).copy()
    merged['differential'] = merged['differential'] + OFF
    shifted = build_location_data(LOC, merged)
    assert len(shifted.index) == len(raw.index) and (shifted.index == raw.index).all()

    st = start_positions(raw)
    idx = raw.index
    ts = lambda s: pd.Timestamp(s, tz=idx.tz)  # noqa: E731
    test = st['test']
    periods = {
        '2023': st['val2023'],
        'test before shift (Nov 2024 - Mar 2025)': test[idx[test] < ts('2025-04-01')],
        'test after shift (May 2025 - Jan 2026)': test[idx[test] >= ts('2025-05-01')],
    }
    t_all = np.concatenate(list(periods.values()))
    obs = np.stack([raw.diff[t + 1:t + HORIZON + 1] for t in t_all])
    d0 = raw.diff[t_all]
    rise = (np.nanmax(obs[:, :72], axis=1) - d0) >= RISE_M
    week = idx[t_all].tz_convert('UTC').to_period('W').astype(str)
    which = np.concatenate([[k] * len(v) for k, v in periods.items()])

    preds = {}
    for label, (tag, inputs) in SETS.items():
        ns = names(tag)
        if not ns:
            print(f'{label}: no models', flush=True)
            continue
        print(f'{label}: {len(ns)} copies', flush=True)
        preds[(label, 'as measured')] = predict_hybrid(ns, LOC, with_extra(raw, inputs), t_all)
        preds[(label, '+4.5 cm offset')] = predict_hybrid(ns, LOC, with_extra(shifted, inputs), t_all) - OFF

    def mae(p, m, a, b):
        return float(np.nanmean(np.abs(p[m, a:b] - obs[m, a:b])))

    def bias(p, m, a, b):
        return float(np.nanmean(p[m, a:b] - obs[m, a:b]))

    def vs_main(p, pm, m, a, b):
        """% change in MAE vs main (negative = better), 90% range resampling whole weeks."""
        ea = np.nanmean(np.abs(pm[m, a:b] - obs[m, a:b]), axis=1)
        eb = np.nanmean(np.abs(p[m, a:b] - obs[m, a:b]), axis=1)
        ok = np.isfinite(ea) & np.isfinite(eb)
        g = pd.DataFrame({'w': week[m][ok], 'a': ea[ok], 'b': eb[ok]}).groupby('w').sum()
        est = 100 * (g.b.sum() / g.a.sum() - 1)
        bs = [100 * (s.b.sum() / s.a.sum() - 1)
              for s in (g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for _ in range(1000))]
        return round(est, 1), round(float(np.percentile(bs, 5)), 1), round(float(np.percentile(bs, 95)), 1)

    report = {'offset_m': OFF, 'rise_threshold_m': RISE_M, 'periods': {}}
    for pname in periods:
        for subset in ('all starts', f'rises (>= {RISE_M:.2f} m in 72 h)'):
            m = (which == pname) & (rise if subset.startswith('rises') else True)
            if m.sum() < 10:
                continue
            key = f'{pname} | {subset}'
            rep = {'n': int(m.sum())}
            print(f'\n=== {key}  (n={int(m.sum())})')
            for cond in ('as measured', '+4.5 cm offset'):
                if pname != 'test after shift (May 2025 - Jan 2026)' and cond != 'as measured':
                    continue
                pm = preds.get(('main', cond))
                for label in SETS:
                    p = preds.get((label, cond))
                    if p is None:
                        continue
                    row = {b: round(mae(p, m, *r), 4) for b, r in BUCKETS.items()}
                    row['bias 25-168h'] = round(bias(p, m, 24, 168), 4)
                    if label != 'main':
                        row['vs main'] = {b: vs_main(p, pm, m, *r) for b, r in BUCKETS.items()}
                    rep[f'{label} [{cond}]'] = row
                    cells = '  '.join(f'{b} {row[b]:.4f}' for b in BUCKETS)
                    extra = ''
                    if 'vs main' in row:
                        extra = '  vs main: ' + '  '.join(f'{b} {v[0]:+.1f}% [{v[1]:+.0f},{v[2]:+.0f}]'
                                                          for b, v in row['vs main'].items())
                    print(f'  {label:24s} {cond:15s} {cells}  bias {row["bias 25-168h"]:+.4f}{extra}', flush=True)
            report['periods'][key] = rep

    out = ROOT / 'figures' / 'eval' / 'isis_shift_comparison.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f'\nwritten {out}')


if __name__ == '__main__':
    main()
