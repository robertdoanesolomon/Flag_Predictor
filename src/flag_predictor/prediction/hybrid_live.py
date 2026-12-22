"""
Live ensemble forecasts with the physics hybrid (the beta page).

The production history (`prepare_training_data`) only has rows where the
differential exists, so it has a months-long hole between the end of the
differential archive and the EA API's 4-week window. The hybrid's encoder
needs ~35 days of continuous rain, so this module builds its own hourly frame:

* rain: EA API readings (last ~4 weeks) on top of recent gauge CSVs
  (data/recent_rainfall, refreshed daily in CI; falls back to
  data/rainfall_training_data), for exactly the gauges the model trained on;
* flow and differential: the production frame's API values.

Forecast rain comes from the 19-gauge ECMWF AIFS ensemble so every training
gauge has a forecast. Downloads are cached per process, so running three
locations fetches them once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import traceback
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..data.api import fetch_rainfall_data, get_rainfall_forecast_ensemble
from ..data.gauge_qc import COORDS as GAUGE_COORDS, clean_rain
from ..data.loader import load_historical_rainfall
from ..models.candidates import batch_paths, ensemble_predictor
from ..models.physics_models import M3S_PER_MM_H

HYBRID_MODELS = ['hybrid_c1_ps'] + [f'hybrid_c1_ps_s{i}' for i in range(1, 5)]
MODEL_TAG = 'hybrid_c1_ps'
# Optional per-location override with the hybrid that also gets continuous-
# simulation encoder inputs (hybrid_simfeat; see the October section of
# EXPERIMENTS.md). Off: all three locations use the plain hybrid above.
# Example: {'isis': {'tag': 'hybrid_simfeat', 'core': 'cs_cos',
#                    'names': ['hybrid_simfeat'] + [f'hybrid_simfeat_s{i}' for i in range(1, 5)]}}
SIMFEAT_MODELS: dict = {}
# Trial models with extra encoder inputs, for the preview page only (generate_all_location_figures
# --preview-model; models/extra_inputs.py). Used for a location only where its copies exist.
# hybrid_sr: measured soil moisture plus how far each upstream tributary is above its 14-day low
# (backtest: better at Godstow, worse at the Isis, so the Isis has none; EXPERIMENTS.md).
# hybrid_su: all 26 inputs (worse at the Isis, level at Godstow).
VARIANTS: dict = {
    'hybrid_sr': {'names': ['hybrid_sr'] + [f'hybrid_sr_s{i}' for i in range(1, 5)]},
    'hybrid_su': {'names': ['hybrid_su'] + [f'hybrid_su_s{i}' for i in range(1, 5)]},
    # + Hannington Bridge. On the main page for all three stretches 30 Nov - 22 Dec 2026, now its first fallback; as a
    # preview trial it is limited to Godstow and Wallingford, so /preview's Isis shows the main page's.
    'hybrid_srh': {'names': ['hybrid_srh'] + [f'hybrid_srh_s{i}' for i in range(1, 5)],
                   'locations': ['godstow', 'wallingford']},
    # The deployed model with the differential raised by config.MODEL_INPUT_OFFSET inside the model only.
    'hybrid_offset': {'names': HYBRID_MODELS, 'locations': ['isis'], 'input_offset': True},
    # One catchment model for all three stretches (models/shared_catchment.py, prediction/shared_live.py).
    # Needs every stretch's live frame, so generate_all_location_figures runs it after the main forecasts.
    'hybrid_shared': {'names': ['hybrid_shared'] + [f'hybrid_shared_s{i}' for i in range(1, 5)], 'joint': True},
    # hybrid_srh trained again on forecast starts to 10 Dec 2026 (train_flow_network.py retrain-main). The Isis
    # copies were trained with the main page's input offset from Apr 2025 on, so they need it live too.
    'hybrid_srh26': {'names': ['hybrid_srh26'] + [f'hybrid_srh26_s{i}' for i in range(1, 5)]},
    # The flow-network model (models/flow_network.py, starts from measured flows) averaged 50/50 with
    # hybrid_srh26 (prediction/flow_live.py). On the main page since 22 Dec 2026 (MAIN_MODEL).
    'hybrid_flow': {'names': [f'flow_net_s{i}' for i in range(5)], 'joint': True, 'prefix': ''},
}
# The model on the main page, per stretch: a VARIANTS key, or missing for the deployed hybrid (MODEL_TAG).
# hybrid_flow on all three from 22 Dec 2026 (EXPERIMENTS.md "December 2026: start from measured flows"); if it fails,
# the models in MAIN_FALLBACKS in turn (hybrid_srh: the main page's until then).
# Main runs keep the main-page input offset (Isis +4.5 cm), and fall back
# to the deployed hybrid, with a note, if the model or its extra inputs fail.
MAIN_MODEL: dict = {'isis': 'hybrid_flow', 'godstow': 'hybrid_flow', 'wallingford': 'hybrid_flow'}
MAIN_FALLBACKS = ('hybrid_srh',)


def pick_variant(variant: Optional[str], location: str, models_dir: Optional[Path] = None) -> Optional[str]:
    """The first of a comma-separated list of trial models that can run for ``location`` (or None)."""
    for v in (variant or '').split(','):
        v = v.strip()
        if v and variant_available(v, location, models_dir):
            return v
    return None


def input_offset(location: str, variant: Optional[str]) -> float:
    """Model input offset (m) for this run: the trial `hybrid_offset`, or the main model once switched on."""
    from ..config import MODEL_INPUT_OFFSET_ON_MAIN, model_input_offset
    if variant:
        return model_input_offset(location) if VARIANTS.get(variant, {}).get('input_offset') else 0.0
    return model_input_offset(location) if MODEL_INPUT_OFFSET_ON_MAIN else 0.0


def variant_available(variant: str, location: str, models_dir: Optional[Path] = None) -> bool:
    if variant and ',' in variant:
        return pick_variant(variant, location, models_dir) is not None
    models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parents[3] / 'models'
    v = VARIANTS.get(variant)
    if v and v.get('locations') and location not in v['locations']:
        return False
    if v and v.get('joint'):
        return any((models_dir / f"{v.get('prefix', 'shared_')}{n}.pt").exists() for n in v['names'])
    if v and v.get('input_offset'):
        from ..config import model_input_offset
        if not model_input_offset(location):
            return False
    return bool(v) and any((models_dir / f'redesign_{n}_{location}.pt').exists() for n in v['names'])


def is_joint(variant: Optional[str]) -> bool:
    return bool(variant) and bool(VARIANTS.get(variant, {}).get('joint'))


def register_frame(location: str, frame: pd.DataFrame) -> None:
    """Keep each stretch's live frame for the shared catchment model (which needs all three)."""
    _cache.setdefault('frames', {})[location] = frame


def variant_extra(variant: str, index: pd.DatetimeIndex, project_root: Path) -> pd.DataFrame:
    key = f'extra_{index[0]}_{index[-1]}'          # the same columns for every variant: fetched once
    if key not in _cache:
        from ..models.extra_inputs import live_extra
        _cache[key] = live_extra(index, project_root)
    return _cache[key]
# Model-error library (build_error_library.py); missing file = rain spread only.
ERROR_LIBRARY = 'error_library_{tag}_{location}.npz'
HORIZON = 240
HISTORY_DAYS = 60
# Lock-keeper step layer (step_layer.py): a stepped copy of every outcome (held
# levels and daytime jumps) plus the flag-change box, for the preview page.
# The main page keeps the smooth forecast. Off, or a missing
# models/step_layer_<location>.json, = no stepped copy.
STEP_LAYER = True
# Gauge outages up to this long, once the gauge is back, are bridged before the encoder sees
# them (fill_outage; gap test in EXPERIMENTS.md "Gauge outages")...
OUTAGE_FILL_MAX_H = 14 * 24
# ...but only for the first hours after it is back: by then the bridge helps the first two
# days a lot (Isis, 7-12 day outage, 1 h back: 48 h error 2.0 cm vs 3.0-3.3 cm unbridged,
# 1.9 cm with no outage); a day after, the unbridged forecast is as good or better.
OUTAGE_BRIDGE_FOR_H = 12
# Neighbouring stretch for each, with the 2019-2026 slope of 24 h changes (this on neighbour);
# the slope used is this, pulled towards the slope fitted on the two weeks before the outage
# when the neighbour moved enough then to show it.
OUTAGE_NEIGHBOUR = {'isis': ('godstow', 0.67), 'godstow': ('isis', 0.96), 'wallingford': ('isis', 1.18)}
# A reading older than this = the gauge is offline (the page's "stale" label).
STALE_H = 4
# Readings more than this old: the hours since are estimated from the neighbouring stretch (a short
# gap is drawn dotted on the page but not flagged as an outage until STALE_H).
NOWCAST_AFTER_H = 1

# Gauges each location's hybrid was trained on (the column order of the
# training frame; the encoder's rain features sum over exactly these).
_ALL_GAUGES = [
    'Aylesbury', 'Worsham', 'Osney', 'Bourton', 'Abingdon', 'St', 'Swindon', 'Eynsham',
    'Chipping', 'Stanford', 'Rapsgate', 'Wheatley', 'Stowell', 'Cleeve', 'Shorncote',
    'Benson', 'Grimsbury',
]
TRAINING_GAUGES = {
    'isis': _ALL_GAUGES,
    'wallingford': _ALL_GAUGES,
    'godstow': [g for g in _ALL_GAUGES if g != 'Grimsbury'],
}

_cache: Dict[str, object] = {}


def _to_utc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index)
    df.index = df.index.tz_localize('UTC') if df.index.tz is None else df.index.tz_convert('UTC')
    return df


def _short_gauge_name(col: str) -> str:
    after = col.split('mm_', 1)[1] if 'mm_' in col else col
    return after.split('-')[0]


def _gauge_csv_rain(project_root: Path) -> pd.DataFrame:
    if 'csv' not in _cache:
        rain_dir = 'data/recent_rainfall/'
        if not list((project_root / rain_dir).glob('*.csv')):
            rain_dir = 'data/rainfall_training_data/'
        raw = load_historical_rainfall(rainfall_dir=rain_dir, project_root=project_root,
                                       location='wallingford', verbose=False)
        raw = _to_utc(raw).rename(columns=_short_gauge_name)
        raw = raw.loc[:, ~raw.columns.duplicated()].astype(float)
        cutoff = pd.Timestamp.utcnow() - pd.Timedelta(days=HISTORY_DAYS + 10)
        raw = raw.loc[raw.index >= cutoff]
        _cache['csv'] = raw.resample('1h').sum(min_count=1).clip(lower=0, upper=50)
    return _cache['csv']


def _api_rain() -> pd.DataFrame:
    if 'api' not in _cache:
        try:
            api = fetch_rainfall_data(location='wallingford', verbose=False)
            api = _to_utc(api).astype(float)
            _cache['api'] = api.resample('1h').sum(min_count=1).clip(lower=0, upper=50)
        except Exception as exc:  # the gauge CSVs still cover most of the window
            print(f"  [beta] API rain fetch failed ({exc}); using gauge CSVs only")
            _cache['api'] = pd.DataFrame()
    return _cache['api']


def rain_forecast(n_members: int) -> pd.DataFrame:
    """19-gauge ensemble forecast, fetched once per process."""
    key = f'forecast_{n_members}'
    if key not in _cache:
        _cache[key] = get_rainfall_forecast_ensemble(location='wallingford', n_members=n_members)
    return _cache[key]


def fill_outage(diff: pd.Series, neighbour: Optional[pd.Series] = None, slope: float = 1.0,
                max_hours: int = OUTAGE_FILL_MAX_H, fit_hours: int = 14 * 24) -> pd.Series:
    """Bridge gauge outages (runs of missing hours between two readings).

    The encoder only interpolates gaps up to a day itself; a longer hole left as NaN
    inside its 100 h window skews the forecast once the gauge is back. A hole longer
    than a day is shaped by a neighbouring stretch's differential when that has data
    through the hole (d = b * neighbour + a residual drawn straight between the
    readings either side; b is ``slope`` pulled towards the slope fitted on the
    ``fit_hours`` before the hole when the neighbour moved enough then), otherwise
    bridged with a straight line. Holes at the start of the frame (before the API
    window) and runs longer than ``max_hours`` stay NaN.
    """
    na = diff.isna().to_numpy()
    if not na.any() or (~na).sum() < 2:
        return diff
    out = diff.copy()
    straight = diff.interpolate(method='time', limit_area='inside')
    nb = neighbour.reindex(diff.index) if neighbour is not None else None
    edges = np.flatnonzero(np.diff(np.r_[0, na.astype(int), 0]))
    shaped = bridged = 0
    for i0, i1 in zip(edges[::2], edges[1::2]):          # missing run diff[i0:i1]
        if i0 == 0 or i1 == len(diff) or i1 - i0 > max_hours:
            continue
        seg = straight.iloc[i0:i1]
        if nb is not None and i1 - i0 > 24 and nb.iloc[i0:i1].notna().mean() > 0.8:
            pre = pd.DataFrame({'d': diff.iloc[max(0, i0 - fit_hours):i0],
                                'n': nb.iloc[max(0, i0 - fit_hours):i0]}).dropna()
            ends = nb.iloc[[i0 - 1, i1]]
            if len(pre) >= 48 and ends.notna().all():
                var = float(pre['n'].var())
                fit = float(np.polyfit(pre['n'], pre['d'], 1)[0]) if var > 0 else slope
                w = var / (var + 0.03 ** 2)
                b = float(np.clip(w * fit + (1 - w) * slope, 0.0, 2.5))
                n_seg = nb.iloc[i0 - 1:i1 + 1].interpolate(limit_area='inside')
                r = (diff.iloc[i0 - 1:i1 + 1] - b * n_seg).interpolate(method='time', limit_area='inside')
                seg = (r + b * n_seg).iloc[1:-1]
                shaped += i1 - i0
        out.iloc[i0:i1] = seg.to_numpy()
        bridged += i1 - i0
    if bridged:
        print(f"  [beta] bridged {bridged} missing differential hours (gauge outage); "
              f"{shaped} shaped by the neighbouring stretch, the rest a straight line")
    return out


def blend_slope(pre_d: pd.Series, pre_n: pd.Series, slope: float) -> float:
    """The long-run neighbour slope, pulled towards the slope fitted on the weeks before an outage
    when the neighbour moved enough then to show it (as fill_outage)."""
    pre = pd.DataFrame({'d': pre_d, 'n': pre_n}).dropna()
    if len(pre) < 48:
        return slope
    var = float(pre['n'].var())
    fit = float(np.polyfit(pre['n'], pre['d'], 1)[0]) if var > 0 else slope
    w = var / (var + 0.03 ** 2)
    return float(np.clip(w * fit + (1 - w) * slope, 0.0, 2.5))


NOWCAST_RAMP_H = 12


def neighbour_nowcast(diff: pd.Series, neighbour: pd.Series, slope: float, until: pd.Timestamp,
                      fit_hours: int = 14 * 24) -> Optional[pd.Series]:
    """This stretch's differential after its last reading, estimated from the neighbour while the
    gauge is offline: d(t) = d_last + b * (n(t) - n(t_last)), hourly to ``until``.

    ``diff`` ends at (or holds NaN after) the last reading; ``neighbour`` must have data at the
    last reading and through to ``until`` (short gaps are interpolated). None if it hasn't.
    """
    d = diff.dropna()
    if len(d) == 0:
        return None
    t_last = d.index[-1]
    if until <= t_last:
        return None
    grid = pd.date_range(t_last, until, freq='1h')
    n = neighbour.reindex(neighbour.index.union(grid)).interpolate(method='time', limit=6,
                                                                   limit_area='inside').reindex(grid)
    if not np.isfinite(n.iloc[0]) or n.iloc[1:].isna().mean() > 0.2 or not np.isfinite(n.iloc[-1]):
        return None
    n = n.ffill()
    pre = slice(t_last - pd.Timedelta(hours=fit_hours), t_last)
    b = blend_slope(d.loc[pre], neighbour.reindex(d.loc[pre].index), slope)
    # The neighbour's movement is faded in over the first NOWCAST_RAMP_H hours: over a few hours the
    # stretch usually changes less than its neighbour's wobble suggests (gate moves, gauge noise), so
    # holding the last reading is better at first and the estimate better after. 2019-2026 backtest:
    # the faded estimate is as good as or better than either at every gap length (EXPERIMENTS.md).
    hours = np.arange(len(n), dtype=float)
    w = np.minimum(hours / NOWCAST_RAMP_H, 1.0)
    est = float(d.iloc[-1]) + w * b * (n - float(n.iloc[0]))
    return est.iloc[1:]


# Error of neighbour_nowcast (Isis <-> Godstow, 2019-2026, backtest_outage_nowcast.py): its standard
# deviation grows about as the square root of the time the gauge has been down, larger in the
# middle of the range where the flags change. sd = a * sqrt(days) (x mid factor in the band given).
NOWCAST_ERROR = {
    'isis': {'a': 0.026, 'mid': (0.215, 0.535), 'mid_factor': 1.38},
    'godstow': {'a': 0.022, 'mid': (0.30, 1.0), 'mid_factor': 1.61},
    # Wallingford from the Isis (slope 1.18), 2019-2026, 1500 starts: mean error 0.035 m after 1 day,
    # 0.073 m after 5, 0.112 m after 14 (holding the last reading: 0.052 / 0.176 / 0.304 m). No flags here.
    'wallingford': {'a': 0.061, 'mid': (0.0, 0.0), 'mid_factor': 1.0},
}
# Beyond this long (5 days) the page marks the estimate low confidence. Alerts from an estimate need
# a 70% chance and stop after 10 days (push/alerts.py).
NOWCAST_CONFIDENT_H = 5 * 24


def nowcast_error_sd(location: str, hours: float, level: float) -> float:
    p = NOWCAST_ERROR.get(location)
    if not p:
        return 0.0
    sd = p['a'] * np.sqrt(max(hours, 1.0) / 24.0)
    lo, hi = p['mid']
    return float(sd * (p['mid_factor'] if lo <= level < hi else 1.0))


def checked_rain(grid: pd.DatetimeIndex, project_root: Optional[Path] = None) -> pd.DataFrame:
    """Hourly rain at every gauge on ``grid`` (UTC): EA API readings on top of the gauge CSVs, with
    faulty gauges blanked and every gap filled from the nearest reporting gauges (data/gauge_qc.py).
    All 19 gauges go into the check, so gauges the model doesn't use still serve as neighbours.
    The check's findings are in ``.attrs['gauge_check']``."""
    key = ('checked', grid[0], grid[-1], len(grid))
    if key not in _cache:
        gauges = list(GAUGE_COORDS)
        api = _api_rain()
        rain = api.reindex(index=grid, columns=gauges) if len(api) else pd.DataFrame(index=grid, columns=gauges, dtype=float)
        if project_root is not None:
            rain = rain.combine_first(_gauge_csv_rain(project_root).reindex(index=grid, columns=gauges))
        verbose = not any(isinstance(k, tuple) and k[0] == 'checked' for k in _cache)
        clean, report = clean_rain(rain.astype(float), verbose=verbose)
        clean.attrs['gauge_check'] = report
        _cache[key] = clean
    return _cache[key]


def gauge_check_report() -> Dict[str, dict]:
    """Findings of the latest gauge check this run (gauge -> details), for the page."""
    for k in reversed(list(_cache)):
        if isinstance(k, tuple) and k[0] == 'checked':
            return _cache[k].attrs.get('gauge_check', {})
    return {}


def recent_gauge_rain(stations: List[str], hours: int = 24 * 10) -> Optional[pd.Series]:
    """Hourly mean rain (mm) over these gauges, checked and gap-filled (checked_rain), up to the
    current hour, UTC-naive index, or None. For the page's rain history."""
    api = _api_rain()
    if not len(api):
        return None
    end = pd.Timestamp.now('UTC').floor('1h')
    clean = checked_rain(pd.date_range(end - pd.Timedelta(hours=hours), end, freq='1h'))
    cols = [c for c in stations if c in clean.columns]
    if not cols:
        return None
    out = clean[cols].clip(lower=0).mean(axis=1)
    out.index = out.index.tz_convert('UTC').tz_localize(None)
    return out


def _recent_flow() -> Optional[pd.Series]:
    if 'flow' not in _cache:
        try:
            from ..data.api import fetch_flow_data
            f = fetch_flow_data(verbose=False)   # same request as the data pipeline (90 days)
            _cache['flow'] = _to_utc(f)['flow_m3s_Farmoor'].resample('1h').mean() if len(f) else None
        except Exception as exc:
            print(f"  [nowcast] no Farmoor flow ({exc})")
            _cache['flow'] = None
    return _cache['flow']


def outage_nowcast(location: str, merged_df: pd.DataFrame, now: Optional[pd.Timestamp] = None):
    """(history, info): while this stretch's gauges are offline (last reading more than
    STALE_H old) and its neighbour's are not, the history extended hourly to the neighbour's
    last reading with the differential estimated from it (neighbour_nowcast), so the forecast
    starts now instead of at the last reading. info = {'from', 'last_reading', 'hours', ...};
    (merged_df, None) when there is no outage or nothing to estimate from.
    """
    if location not in NOWCAST_ERROR or len(merged_df) == 0:
        return merged_df, None
    merged = _to_utc(merged_df)
    now = (pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)).floor('h')
    now = now.tz_localize('UTC') if now.tz is None else now.tz_convert('UTC')
    diff = merged['differential']
    t_last = diff.last_valid_index()
    # The differential frame carries a gauge's last reading forward up to 1 h, Osney downstream 3 h (data/api.py), so its
    # last row can be hours after the last real reading. Go by the reading times when they are kept:
    # the last hour whose own reading falls inside it.
    # reading_time_core leaves out the gauge held longer (Osney downstream), so its hold is not an estimate.
    rt = merged_df.attrs.get('reading_time_core') or merged_df.attrs.get('reading_time') or {}
    if t_last is not None and rt:
        real = [pd.Timestamp(h).tz_localize('UTC') for h, r in rt.items() if pd.Timestamp(r) >= pd.Timestamp(h)]
        real = [h for h in real if h <= t_last]
        if real and max(real) < t_last:
            t_last = max(real)
            merged = merged.loc[:t_last]
            diff = merged['differential']
    if t_last is None or now - t_last <= pd.Timedelta(hours=NOWCAST_AFTER_H):
        return merged_df, None
    other, slope = OUTAGE_NEIGHBOUR[location]
    nb = _all_differentials().get(other)
    if nb is None or nb.dropna().empty:
        print(f"  [nowcast] {location}: gauges offline, no {other} differential to estimate from")
        return merged_df, None
    nb = nb.resample('1h').mean()
    until = nb.last_valid_index()
    if until is None or now - until > pd.Timedelta(hours=STALE_H) or until <= t_last:
        print(f"  [nowcast] {location}: gauges offline and {other}'s too; no estimate")
        return merged_df, None
    if until - t_last > pd.Timedelta(hours=OUTAGE_FILL_MAX_H):
        print(f"  [nowcast] {location}: offline for more than {OUTAGE_FILL_MAX_H // 24} days; no estimate")
        return merged_df, None
    est = neighbour_nowcast(diff.loc[:t_last], nb, slope, until)
    if est is None:
        print(f"  [nowcast] {location}: {other} has no reading at the last {location} reading; no estimate")
        return merged_df, None
    ext = pd.DataFrame(index=est.index, columns=merged.columns, dtype=float)
    ext['differential'] = est.to_numpy()
    # The frame stopped at the last reading for every column: carry the gauge rain on too, so the
    # page's rain history and totals keep going through the outage.
    try:
        api = _api_rain()
        shared = [c for c in ext.columns if c in api.columns]
        if shared:
            ext[shared] = api.reindex(index=ext.index, columns=shared).to_numpy()
    except Exception as exc:
        print(f"  [nowcast] no gauge rain for the outage hours ({exc})")
    if 'flow_m3s_Farmoor' in ext.columns:
        flow = _recent_flow()
        known = merged['flow_m3s_Farmoor']
        if flow is not None:
            known = known.combine_first(flow)
        else:
            print("  [nowcast] no recent Farmoor flow; the encoder sees it as missing")
        # Carried forward as the data pipeline does for every stretch (merge_and_clean_data): the
        # EA publishes the qualified Farmoor flow days late, so its last value usually stands in.
        ext['flow_m3s_Farmoor'] = known.reindex(known.index.union(ext.index)).ffill().reindex(ext.index)
    out = pd.concat([merged, ext])
    out.attrs = dict(merged_df.attrs)
    tz = merged_df.index.tz
    out.index = out.index.tz_convert(tz) if tz is not None else out.index.tz_localize(None)
    hours = int((until - t_last) / pd.Timedelta(hours=1))
    # The EA time of that last reading, when the frame kept it (the hourly row can be later).
    reading = (merged_df.attrs.get('reading_time') or {}).get(t_last.tz_convert('UTC').tz_localize(None))
    info = {'from': other, 'last_reading': t_last, 'reading_time': reading, 'until': until, 'hours': hours,
            'confident': hours <= NOWCAST_CONFIDENT_H, 'level': float(est.iloc[-1]),
            'sd': nowcast_error_sd(location, hours, float(est.iloc[-1]))}
    print(f"  [nowcast] {location}: gauges offline {hours} h; differential now estimated from {other} "
          f"as {info['level']:.3f} m (sd {info['sd']:.3f} m)")
    return out, info


def _hours_since_outage(diff: pd.Series) -> Optional[int]:
    """Hours of readings since the last run of more than a day of missing hours, or None."""
    na = diff.isna().to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, na.astype(int), 0]))
    ends = [i1 for i0, i1 in zip(edges[::2], edges[1::2]) if i0 > 0 and i1 < len(na) and i1 - i0 > 24]
    return len(na) - ends[-1] if ends else None


def _neighbour_differential(location: str, grid: pd.DatetimeIndex) -> Optional[pd.Series]:
    """The best-correlated other stretch's hourly differential (EA, ~4 weeks), or None."""
    other = OUTAGE_NEIGHBOUR.get(location, (None, 1.0))[0]
    ser = _all_differentials().get(other) if other else None
    if ser is None or len(ser) == 0:
        return None
    return ser.resample('1h').mean().reindex(grid)


class FlowUnavailable(RuntimeError):
    """Neither Farmoor flow nor any stretch's differential to estimate it from: the hybrid is not run,
    and the page keeps the previous forecast, marked stale (generate_all_location_figures)."""


# Without Farmoor flow the hybrid's encoder starts from near-saturated soil (~72% wet against ~45%
# with flow, 16 Nov 2026) and over-forecasts every rise. So while the gauge is offline the flow is
# estimated from the differentials (estimate_flow); short gaps (EA delay) are forward-filled.
FLOW_FFILL_H = 6
FLOW_MAP_FILE = 'flow_from_differential.json'     # fit_flow_from_differential.py
FLOW_DIFF_SMOOTH_H = 24                           # the map is fitted on daily means


def _flow_maps(models_dir: Path) -> Dict[str, tuple]:
    if 'flow_maps' not in _cache:
        import json
        raw = json.loads((Path(models_dir) / FLOW_MAP_FILE).read_text())
        _cache['flow_maps'] = {k: (np.asarray(v['differential']), np.asarray(v['log_flow'])) for k, v in raw.items()}
    return _cache['flow_maps']


def estimate_flow(flow: pd.Series, diffs: Dict[str, pd.Series], maps: Dict[str, tuple]) -> pd.Series:
    """Fill each gap in hourly Farmoor flow from the differentials.

    Anchored to the last real reading before the gap: Q(t) = Q(a) * exp(mean over stretches of
    f(D(t)) - f(D(a))), with D the trailing 24 h mean differential and f the fitted map from
    differential to log flow. Stretches without a differential at both a and t are left out; hours
    with none stay NaN. Before the first real reading nothing is filled.
    """
    out = flow.copy()
    valid = flow.notna()
    if not valid.any():
        return out
    lf = {}
    for loc, d in diffs.items():
        if loc not in maps or d is None:
            continue
        dbar = d.reindex(flow.index).rolling(FLOW_DIFF_SMOOTH_H, min_periods=6).mean()
        x, y = maps[loc]
        lf[loc] = pd.Series(np.where(dbar.notna(), np.interp(dbar.fillna(0.0), x, y), np.nan), index=flow.index)
    if not lf:
        return out
    lf = pd.DataFrame(lf)
    anchor_t = pd.Series(np.where(valid, np.arange(len(flow)), np.nan), index=flow.index).ffill()
    gap = ~valid & anchor_t.notna()
    if not gap.any():
        return out
    pos = anchor_t[gap].astype(int).to_numpy()
    q_a = flow.to_numpy()[pos]
    change = lf[gap].to_numpy() - lf.to_numpy()[pos]          # NaN where a stretch lacks D at a or t
    with np.errstate(invalid='ignore'):
        mean_change = np.nanmean(np.where(np.isfinite(change), change, np.nan), axis=1)
    out[gap] = q_a * np.exp(mean_change)
    return out


def _farmoor_from_gauges(raw: pd.Series, models_dir: Path) -> tuple:
    """(estimate, group) of Farmoor flow from the other live gauges (farmoor_fallback.py), or (None, None)."""
    from ..models.extra_inputs import live_levels
    from ..models.flow_inputs import fetch_live_flows
    from . import farmoor_fallback as ff
    if 'farmoor_gauges' not in _cache:
        got = []
        for fetch in (live_levels, fetch_live_flows):
            try:
                got.append(fetch())
            except Exception as exc:
                print(f"  [flow] {fetch.__name__} failed ({type(exc).__name__}: {exc})")
                got.append(None)
        _cache['farmoor_gauges'] = tuple(got)
    on = lambda f: None if f is None or not len(f) else f.reindex(raw.index)   # noqa: E731
    levels, flows = _cache['farmoor_gauges']
    return ff.estimate(raw, on(levels), on(flows), ff.load(models_dir))


def _live_flow(merged: pd.DataFrame, grid: pd.DatetimeIndex, location: str,
               models_dir: Optional[Path] = None) -> tuple:
    """(hourly Farmoor flow on the grid, last real reading time or None if none needed estimating).

    Gaps up to FLOW_FFILL_H hours are forward-filled. A longer one up to t0 is estimated from the other
    live gauges (farmoor_fallback.py), or failing that, like older gaps, from the differentials
    (estimate_flow); the series' attrs['estimated_from'] says which. Raises FlowUnavailable if t0 still has no flow.
    """
    models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parents[3] / 'models'
    t0 = grid[-1]
    raw = (merged['flow_m3s_Farmoor'].reindex(grid) if 'flow_m3s_Farmoor' in merged
           else pd.Series(np.nan, index=grid))
    last = raw.last_valid_index()
    flow = raw.ffill(limit=FLOW_FFILL_H)
    source = 'the river differentials'
    if pd.isna(flow.iloc[-1]):
        try:
            est, group = _farmoor_from_gauges(raw, models_dir)
            if est is not None:
                flow = flow.combine_first(est)
                source = 'other river gauges'
                print(f"  [flow] Farmoor estimated from the other gauges (group '{group}')")
        except Exception as exc:
            print(f"  [flow] estimate from the other gauges failed ({type(exc).__name__}: {exc})")
    if flow.isna().any() and last is not None:
        diffs = {location: merged['differential'].reindex(grid)}
        try:
            for loc, ser in _all_differentials().items():
                if loc != location and ser is not None and len(ser):
                    diffs[loc] = ser.resample('1h').mean().reindex(grid)
        except Exception as exc:
            print(f"  [flow] other stretches' differentials unavailable ({exc})")
        try:
            est = estimate_flow(raw, diffs, _flow_maps(models_dir))
            # Forward-filled hours keep the reading; only the longer gaps take the estimate.
            flow = flow.combine_first(est)
        except Exception as exc:
            print(f"  [flow] estimate from the differentials failed ({type(exc).__name__}: {exc})")
    if pd.isna(flow.iloc[-1]):
        since = f'since {last}' if last is not None else 'in the last 60 days'
        raise FlowUnavailable(f'no Farmoor flow {since}, and nothing to estimate it from')
    known = last if last is not None else grid[0]
    estimated_since = known if t0 - known > pd.Timedelta(hours=FLOW_FFILL_H) else None
    if estimated_since is not None:
        print(f"  [flow] Farmoor gauge silent since {last}; flow estimated from {source} "
              f"({flow.iloc[-1]:.1f} m³/s now)")
        flow.attrs['estimated_from'] = source
    return flow, estimated_since


def _only_measured_flow(merged: pd.DataFrame) -> pd.DataFrame:
    """``merged`` with Farmoor flow only at hours the gauge reported. The data pipeline (processing/cleaning.py)
    carries the last reading forward for ever, which hid every outage from _live_flow."""
    feed = _recent_flow()
    if 'flow_m3s_Farmoor' not in merged or feed is None or not feed.notna().any():
        return merged
    feed = feed.dropna()
    seen = merged.index.floor('h').isin(feed.index.floor('h'))
    return merged.assign(flow_m3s_Farmoor=merged['flow_m3s_Farmoor'].where(seen | (merged.index < feed.index[0])))


def live_frame(location: str, merged_df: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    """Continuous hourly history ending at the production frame's last hour."""
    merged = _to_utc(merged_df)
    t0 = merged.index[-1]
    grid = pd.date_range(t0 - pd.Timedelta(days=HISTORY_DAYS), t0, freq='1h')
    gauges = TRAINING_GAUGES[location]
    checked = checked_rain(grid, project_root)
    rain = checked[gauges]
    flow, flow_estimated_since = _live_flow(_only_measured_flow(merged), grid, location, project_root / 'models')
    diff = merged['differential'].reindex(grid)
    back = _hours_since_outage(diff)
    if back is not None and back <= OUTAGE_BRIDGE_FOR_H:
        diff = fill_outage(diff, _neighbour_differential(location, grid), OUTAGE_NEIGHBOUR[location][1])
    frame = pd.concat([diff.rename('differential'), rain], axis=1)
    frame['flow_m3s_Farmoor'] = flow
    frame.attrs['flow_estimated_since'] = flow_estimated_since
    frame.attrs['flow_estimated_from'] = flow.attrs.get('estimated_from')
    frame.attrs['gauge_check'] = checked.attrs.get('gauge_check', {})
    missing = rain.isna().all(axis=1).loc[t0 - pd.Timedelta(days=35):].mean()
    if missing > 0.05:
        print(f"  [beta] warning: {missing:.0%} of the last 35 days have no gauge rain")
    return frame


@dataclass
class LiveForecast:
    members: pd.DataFrame                  # (241, members) rain-member trajectories, t0 first
    member_rain: pd.DataFrame              # (240, members) mean-station forecast rain (mm/h)
    total_samples: Optional[np.ndarray]    # (S, 241) members + borrowed model errors, or None
    model_name: str
    note: Optional[str] = None             # why a preferred model was not used, if it wasn't
    # The previous live model (plain hybrid) on the same rain, when the new forecast
    # used a different model; None means the members above are also the previous model's.
    previous_members: Optional[pd.DataFrame] = None
    # Stepped copies (step_layer.py) for the preview page; None if the step layer is off or failed.
    stepped_members: Optional[pd.DataFrame] = None
    stepped_total: Optional[np.ndarray] = None
    # Chance of a flag-band change today / by the end of tomorrow (step_layer.flag_outlook).
    flag_outlook: Optional[dict] = None
    step_triggers: Optional[dict] = None
    level_hist: Optional[np.ndarray] = None       # hourly observed differential, last 49 h to t0
    rain_hist: Optional[np.ndarray] = None        # hourly mean-station rain (mm), last 72 h to t0
    model_state: Optional[dict] = None            # the model's stores now and ahead (model_state_payload)
    flow_estimate: Optional[dict] = None          # Farmoor's stand-in, for a model without model_state (_flow_estimate)


def forecast_ensemble(
    location: str,
    merged_df: pd.DataFrame,
    project_root: Path,
    n_members: int = 51,
    models_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """(241, members) hybrid-ensemble forecast from the last observed hour."""
    return forecast_with_uncertainty(location, merged_df, project_root, n_members, models_dir).members


def model_error_samples(location: str, frame: pd.DataFrame, members: pd.DataFrame,
                        member_rain: pd.DataFrame, models_dir: Path, tag: str = MODEL_TAG,
                        seed: int = 0) -> Optional[np.ndarray]:
    """Rain members plus errors borrowed from the model's past forecasts in similar situations."""
    from .model_error import ErrorLibrary, start_features, total_uncertainty
    path = models_dir / ERROR_LIBRARY.format(tag=tag, location=location)
    if not path.exists():
        print(f"  [model error] no library at {path.name}; showing rain spread only")
        return None
    lib = ErrorLibrary.load(path)
    t0 = frame.index[-1]
    diff = frame['differential']
    d0 = float(diff.iloc[-1])
    near = diff.loc[t0 - pd.Timedelta(hours=26):t0 - pd.Timedelta(hours=22)].dropna()
    d24 = float(near.iloc[len(near) // 2]) if len(near) else float('nan')
    gauges = [g for g in TRAINING_GAUGES[location] if g in frame.columns]
    past = frame[gauges].clip(lower=0).mean(axis=1).fillna(0.0)
    past168 = float(past.iloc[-168:].sum())
    feats = np.stack([
        start_features(d0, d24, member_rain[c].to_numpy(), past168, t0) for c in members.columns
    ])
    samples = total_uncertainty(members.to_numpy().T, feats, lib, seed=seed)
    print(f"  [model error] {samples.shape[0]} outcomes from {len(lib.t0)} past forecasts ({lib.model})")
    return samples


def forecast_with_uncertainty(
    location: str,
    merged_df: pd.DataFrame,
    project_root: Path,
    n_members: int = 51,
    models_dir: Optional[Path] = None,
    with_previous: bool = True,
    start_sd: float = 0.0,
    variant: Optional[str] = None,
    offset: Optional[float] = None,
    main_model: bool = True,
) -> LiveForecast:
    """Hybrid-ensemble forecast plus the model-error outcome cloud.

    ``variant=None`` is the main page: the stretch's MAIN_MODEL (if any), falling back to the deployed
    hybrid if that fails; ``main_model=False`` forces the deployed hybrid. ``offset`` overrides the
    model input offset (default: input_offset(location, variant)).

    With ``with_previous``, a location whose new model differs from the plain
    hybrid also gets the plain hybrid's members on the same rain, for the
    website's "previous model" view.
    """
    models_dir = models_dir or (project_root / 'models')
    main_variant = MAIN_MODEL.get(location) if (variant is None and main_model) else None
    if main_variant:
        why = None
        for v in [main_variant] + [f for f in MAIN_FALLBACKS if f != main_variant] + [None]:       # None: MODEL_TAG
            try:
                live = forecast_with_uncertainty(location, merged_df, project_root, n_members, models_dir,
                                                 with_previous, start_sd, variant=v, main_model=False,
                                                 offset=input_offset(location, None))
            except Exception as exc:
                if v is None:
                    raise
                print(f"\n[WARNING] main model {v} failed for {location} ({type(exc).__name__}: {exc})")
                traceback.print_exc()
                why = why or type(exc).__name__
                continue
            if v != main_variant:
                fallback = f"{main_variant} unavailable ({why}); {v or MODEL_TAG} shown"[:300]
                live.note = f"{live.note}; {fallback}" if live.note else fallback
            return live
    frame = live_frame(location, merged_df, project_root)
    if is_joint(variant):
        return _joint_forecast(location, frame, project_root, n_members, models_dir, start_sd, variant)
    register_frame(location, frame)
    t0 = frame.index[-1]
    forecast = _to_utc(rain_forecast(n_members))
    fut_idx = pd.date_range(t0 + pd.Timedelta(hours=1), periods=HORIZON, freq='1h')
    gauges = TRAINING_GAUGES[location]
    names, tag = HYBRID_MODELS, MODEL_TAG
    extra = None
    note = None
    simfeat = SIMFEAT_MODELS.get(location)
    off = input_offset(location, variant) if offset is None else float(offset)
    # The hybrid sees the differential raised by ``off`` (encoder and D(t0)); its paths are lowered again.
    mframe = frame
    if off:
        mframe = frame.copy()
        mframe['differential'] = frame['differential'] + off
        note = f"model input +{off * 100:.1f} cm (config.MODEL_INPUT_OFFSET)"
        print(f"  [model input] {location}: differential +{off * 100:.1f} cm inside the hybrid")
    if variant and VARIANTS.get(variant, {}).get('input_offset'):
        with_previous = False                 # the deployed model with the input offset only
    elif variant:
        # A trial model with extra encoder inputs (VARIANTS); errors propagate, so a failed trial
        # never quietly shows the deployed model under the trial's name.
        v = VARIANTS[variant]
        names = [n for n in v['names'] if (models_dir / f'redesign_{n}_{location}.pt').exists()]
        if not names:
            raise FileNotFoundError(f'no {variant} models for {location}')
        extra = variant_extra(variant, frame.index, project_root)
        tag, simfeat, with_previous = variant, None, False
        print(f"  [{variant}] {len(names)} trained copies with {extra.shape[1]} extra inputs")
    if simfeat:
        try:
            from .continuous_live import simulation_features
            extra = simulation_features(location, mframe, project_root, models_dir, simfeat['core'])
            names, tag = simfeat['names'], simfeat['tag']
        except Exception as exc:
            note = f"{simfeat['tag']} unavailable: {type(exc).__name__}: {exc}"[:300]
            print(f"  [simfeat] {note}; using {MODEL_TAG}")
    predict = ensemble_predictor(names, location, models_dir=models_dir, extra_features=extra)
    predict_previous = (ensemble_predictor(HYBRID_MODELS, location, models_dir=models_dir)
                        if with_previous and tag != MODEL_TAG else None)
    members: Dict[str, np.ndarray] = {}
    previous: Dict[str, np.ndarray] = {}
    rain_means: Dict[str, np.ndarray] = {}
    state_runs: list = []
    for i in range(n_members):
        cols = {f'{g}_member_{i}': g for g in gauges if f'{g}_member_{i}' in forecast.columns}
        if not cols:
            continue
        member_rain = forecast[list(cols)].rename(columns=cols).reindex(fut_idx).fillna(0.0)
        if hasattr(predict, 'with_states'):
            d_i, q_i, st_i = predict.with_states(mframe, member_rain)
            members[f'member_{i}'] = d_i
            state_runs.append((q_i, st_i))
        else:
            members[f'member_{i}'] = predict(mframe, member_rain)
        if predict_previous is not None:
            previous[f'member_{i}'] = predict_previous(mframe, member_rain)
        rain_means[f'member_{i}'] = member_rain.clip(lower=0).mean(axis=1).to_numpy()
    if not members:
        raise RuntimeError('no forecast-rain members available for the hybrid')
    index = pd.date_range(t0, periods=HORIZON + 1, freq='1h')
    members_df = pd.DataFrame(members, index=index)
    previous_df = pd.DataFrame(previous, index=index) if previous else None
    rain_df = pd.DataFrame(rain_means, index=fut_idx)
    try:
        # matched on the model's own (offset) scale, then lowered with the members
        total = model_error_samples(location, mframe, members_df, rain_df, models_dir, tag=tag)
    except Exception as exc:   # the spread is extra; never lose the forecast over it
        print(f"  [model error] failed ({exc}); showing rain spread only")
        total = None
    if off:
        members_df = members_df - off
        previous_df = previous_df - off if previous_df is not None else None
        total = total - off if total is not None else None
    if start_sd > 0:
        # Starting level estimated (gauges offline, outage_nowcast): every outcome is shifted by a
        # draw of that estimate's error, so the likely range and flag chances carry it.
        base = total if total is not None else members_df.to_numpy().T
        rng = np.random.default_rng(1)
        total = base + rng.normal(0.0, start_sd, size=(base.shape[0], 1))
        print(f"  [nowcast] outcomes widened by the starting estimate's error (sd {start_sd:.3f} m)")
    stepped = (None, None, None, None)
    if STEP_LAYER:
        try:
            stepped = step_forecast(location, frame, members_df, rain_df, total, models_dir)
        except Exception as exc:   # never lose the forecast over the step layer either
            print(f"  [step layer] failed ({type(exc).__name__}: {exc}); no stepped copy")
    model_state = None
    try:
        if state_runs:
            model_state = model_state_payload(location, names, models_dir, index, state_runs, frame)
            if variant and extra is not None and 'soil_vwc' in extra:
                sv = extra['soil_vwc'].dropna()
                if len(sv):
                    model_state['measured_soil'] = {'value': round(float(sv.iloc[-1]), 1), 'site': 'Chimney Meadows',
                                                    'source': 'COSMOS-UK'}
            if variant:
                model_state['variant'] = variant
    except Exception as exc:   # extra, for the preview page; never lose the forecast over it
        print(f"  [model state] skipped ({type(exc).__name__}: {exc})")
    return LiveForecast(members=members_df, member_rain=rain_df, total_samples=total, model_name=tag, note=note,
                        model_state=model_state,
                        previous_members=previous_df, stepped_members=stepped[0], stepped_total=stepped[1],
                        flag_outlook=stepped[2], step_triggers=stepped[3],
                        level_hist=frame['differential'].loc[:t0].to_numpy()[-49:],
                        rain_hist=frame[[g for g in gauges if g in frame.columns]].clip(lower=0).mean(axis=1)
                        .fillna(0.0).loc[:t0].to_numpy()[-72:])


def _joint_forecast(location: str, frame: pd.DataFrame, project_root: Path, n_members: int, models_dir: Path,
                    start_sd: float, variant: str) -> LiveForecast:
    """forecast_with_uncertainty for the shared catchment model (errors propagate, as for other trials)."""
    if variant == 'hybrid_flow':
        return _flow_forecast(location, merged_frame=frame, project_root=project_root, n_members=n_members,
                              models_dir=models_dir, start_sd=start_sd)
    from . import shared_live
    forecast = _to_utc(rain_forecast(n_members))
    members_df, rain_df, state, phys, names = shared_live.forecast(
        location, frame, _cache.get('frames', {}), forecast, n_members, project_root, models_dir,
        VARIANTS[variant]['names'])
    print(f"  [{variant}] {len(names)} trained copies; stretches seen: {sorted(_cache.get('frames', {}))}")
    try:
        total = model_error_samples(location, frame, members_df, rain_df, models_dir, tag=variant)
    except Exception as exc:
        print(f"  [model error] failed ({exc}); showing rain spread only")
        total = None
    if start_sd > 0:
        base = total if total is not None else members_df.to_numpy().T
        rng = np.random.default_rng(1)
        total = base + rng.normal(0.0, start_sd, size=(base.shape[0], 1))
    stepped = (None, None, None, None)
    if STEP_LAYER:
        try:
            stepped = step_forecast(location, frame, members_df, rain_df, total, models_dir)
        except Exception as exc:
            print(f"  [step layer] failed ({type(exc).__name__}: {exc}); no stepped copy")
    try:
        model_state = shared_live.state_payload(location, members_df.index, state, phys)
    except Exception as exc:
        print(f"  [model state] skipped ({type(exc).__name__}: {exc})")
        model_state = None
    gauges = [g for g in TRAINING_GAUGES[location] if g in frame.columns]
    t0 = frame.index[-1]
    return LiveForecast(members=members_df, member_rain=rain_df, total_samples=total, model_name=variant,
                        model_state=model_state, stepped_members=stepped[0], stepped_total=stepped[1],
                        flag_outlook=stepped[2], step_triggers=stepped[3],
                        level_hist=frame['differential'].loc[:t0].to_numpy()[-49:],
                        rain_hist=frame[gauges].clip(lower=0).mean(axis=1).fillna(0.0).loc[:t0].to_numpy()[-72:])


def member_rain(forecast: pd.DataFrame, gauges: List[str], fut: pd.DatetimeIndex, members: List[str]) -> np.ndarray:
    """(M, G, H) forecast rain (mm/h, >= 0; a missing hour is 0; NaN = the forecast lacks that gauge) from columns
    '<gauge>_<member>'."""
    vals = forecast.to_numpy(float) if forecast.index.equals(fut) else forecast.reindex(fut).to_numpy(float)
    pos = forecast.columns.get_indexer([f'{g}_{m}' for m in members for g in gauges])
    out = np.nan_to_num(vals.T[pos], nan=0.0).clip(min=0.0)
    out[pos < 0] = np.nan
    return out.reshape(len(members), len(gauges), len(fut))


def retrained_members(location: str, frame: pd.DataFrame, columns: List[str], project_root: Path, models_dir: Path,
                      variant: str = 'hybrid_srh26') -> Optional[pd.DataFrame]:
    """The retrained main model's path for each rain member in ``columns``, with the main page's input offset.
    None if its copies are not there. Only the paths: no spread, step layer or stores."""
    names = [n for n in VARIANTS[variant]['names'] if (Path(models_dir) / f'redesign_{n}_{location}.pt').exists()]
    if not names:
        return None
    off = input_offset(location, None)
    mframe = frame.assign(differential=frame['differential'] + off)
    t0 = frame.index[-1]
    fut = pd.date_range(t0 + pd.Timedelta(hours=1), periods=HORIZON, freq='1h')
    rain = member_rain(_to_utc(rain_forecast(len(columns))), TRAINING_GAUGES[location], fut, columns)
    paths = batch_paths(names, location, mframe, np.nanmean(rain, axis=1), models_dir,
                        variant_extra(variant, frame.index, project_root)) - off
    return pd.DataFrame(paths.T, index=pd.date_range(t0, periods=HORIZON + 1, freq='1h'), columns=list(columns))


def _all_stretches() -> Dict[str, pd.DataFrame]:
    """The live frames of the stretches forecast so far this run, and the differential alone of the others."""
    frames = dict(_cache.get('frames', {}))
    if len(frames) < len(TRAINING_GAUGES):
        for loc, ser in _all_differentials().items():
            if loc not in frames and ser is not None and len(ser):
                frames[loc] = ser.resample('1h').mean().to_frame('differential')
    return frames


def _flow_forecast(location: str, merged_frame: pd.DataFrame, project_root: Path, n_members: int, models_dir: Path,
                   start_sd: float) -> LiveForecast:
    """hybrid_flow: the flow network averaged with the retrained reservoir hybrid (flow_live.py). Errors propagate,
    so the page falls back to a whole model rather than half of this one."""
    from . import flow_live
    tag = flow_live.TAG
    flow_live.prefetch(project_root)          # the flows arrive while the levels are fetched
    register_frame(location, merged_frame)
    t0 = merged_frame.index[-1]
    fut = pd.date_range(t0 + pd.Timedelta(hours=1), periods=HORIZON, freq='1h')
    forecast = _to_utc(rain_forecast(n_members))
    gauges = TRAINING_GAUGES[location]
    columns = [f'member_{i}' for i in range(n_members) if any(f'{g}_member_{i}' in forecast.columns for g in gauges)]
    if not columns:
        raise RuntimeError('no forecast-rain members available for the hybrid')
    half = retrained_members(location, merged_frame, columns, project_root, models_dir)
    if half is None:
        raise FileNotFoundError(f'no hybrid_srh26 models for {location}')
    members_df = flow_live.forecast(location, merged_frame, _all_stretches(), forecast, n_members, project_root,
                                    models_dir, half)
    rain_df = pd.DataFrame(np.nanmean(member_rain(forecast, gauges, fut, list(members_df.columns)), axis=1).T,
                           index=fut, columns=members_df.columns)
    try:
        total = model_error_samples(location, merged_frame, members_df, rain_df, models_dir, tag=tag)
    except Exception as exc:
        print(f"  [model error] failed ({exc}); showing rain spread only")
        total = None
    if start_sd > 0:
        base = total if total is not None else members_df.to_numpy().T
        rng = np.random.default_rng(1)
        total = base + rng.normal(0.0, start_sd, size=(base.shape[0], 1))
    stepped = (None, None, None, None)
    if STEP_LAYER:
        try:
            stepped = step_forecast(location, merged_frame, members_df, rain_df, total, models_dir)
        except Exception as exc:
            print(f"  [step layer] failed ({type(exc).__name__}: {exc}); no stepped copy")
    return LiveForecast(members=members_df, member_rain=rain_df, total_samples=total, model_name=tag,
                        stepped_members=stepped[0], stepped_total=stepped[1], flag_outlook=stepped[2],
                        step_triggers=stepped[3], flow_estimate=_flow_estimate(merged_frame),
                        level_hist=merged_frame['differential'].loc[:t0].to_numpy()[-49:],
                        rain_hist=merged_frame[[g for g in gauges if g in merged_frame.columns]].clip(lower=0)
                        .mean(axis=1).fillna(0.0).loc[:t0].to_numpy()[-72:])


def _flow_estimate(frame: pd.DataFrame) -> Optional[dict]:
    """What the model was given for Farmoor while its gauge is silent (value, from, since), else None."""
    since = frame.attrs.get('flow_estimated_since')
    if since is None or 'flow_m3s_Farmoor' not in frame:
        return None
    return {'value': round(float(frame['flow_m3s_Farmoor'].iloc[-1]), 1),
            'from': frame.attrs.get('flow_estimated_from') or 'the river differentials',
            'since': pd.Timestamp(since).tz_convert('UTC').tz_localize(None).isoformat()}


STATE_NAMES = ('soil', 'quick', 'medium', 'slow', 'channel')
STATE_EVERY_H = 3


def model_state_payload(location: str, names: List[str], models_dir: Path, index: pd.DatetimeIndex,
                        runs: list, frame: pd.DataFrame) -> dict:
    """The hybrid's internal stores (mean of the trained copies), now and over the forecast.

    runs: per rain member, (outflow mm/h (240,), states (241, 5)). Stores are mm of water over the
    catchment; soil is the wetness fraction (0-1); flow is the channel's outflow in m³/s.
    Series every STATE_EVERY_H hours: mean and 10th/90th percentiles over the rain members.
    """
    from ..models.physics_train import load_candidate
    st = np.stack([r[1] for r in runs])                     # (M, 241, 5)
    q = np.stack([r[0] for r in runs]) * M3S_PER_MM_H       # (M, 240) m³/s
    flow = np.concatenate([q[:, :1], q], axis=1)            # t0 shown as the first hour's outflow
    keep = np.arange(0, st.shape[1], STATE_EVERY_H)
    series = {}
    for j, name in enumerate(STATE_NAMES + ('flow',)):
        v = flow if name == 'flow' else st[:, :, j]
        if name == 'soil':
            v = v * 100.0
        v = v[:, keep]
        series[name] = {'mean': np.round(v.mean(0), 2).tolist(),
                        'p10': np.round(np.percentile(v, 10, axis=0), 2).tolist(),
                        'p90': np.round(np.percentile(v, 90, axis=0), 2).tolist()}
    now = {name: series[name]['mean'][0] for name in series}
    params = {}
    for n in names:
        for k, v in load_candidate(n, location, models_dir)[0].describe().items():
            params.setdefault(k, []).append(v)
    params = {k: round(float(np.mean(v)), 4) for k, v in params.items()}
    out = {'times': [t.tz_convert('UTC').tz_localize(None).isoformat() for t in index[keep]],
           'now': now, 'series': series, 'params': params, 'every_h': STATE_EVERY_H}
    # The last real Farmoor measurement (the frame's flow is carried forward over the EA's delay).
    f = _recent_flow()
    f = f.dropna() if f is not None else pd.Series(dtype=float)
    if not len(f) and 'flow_m3s_Farmoor' in frame:
        f = frame['flow_m3s_Farmoor'].loc[:index[0]].dropna()
    if len(f):
        out['farmoor_flow'] = {'value': round(float(f.iloc[-1]), 1),
                               'time': f.index[-1].tz_convert('UTC').tz_localize(None).isoformat()}
    est = _flow_estimate(frame)
    if est:
        out['farmoor_flow_estimate'] = est
    print(f"  [model state] soil {now['soil']:.0f}% wet; stores quick {now['quick']:.1f}, medium "
          f"{now['medium']:.1f}, slow {now['slow']:.1f}, channel {now['channel']:.1f} mm; flow {now['flow']:.1f} m³/s")
    return out


def _all_differentials() -> Dict[str, pd.Series]:
    """Hourly differential of every stretch from one EA fetch (cached per process), for the jump triggers."""
    if 'levels' not in _cache:
        from ..data.api import (calculate_godstow_differential, calculate_isis_differential,
                                calculate_wallingford_differential, fetch_river_level_data)
        out: Dict[str, pd.Series] = {}
        try:
            levels = fetch_river_level_data(verbose=False)
            iu = levels.get('iffley_upstream')
            if iu is not None and not iu.empty and 'level' in iu.columns:
                _cache['iffley_upstream'] = _to_utc(iu[['level']])['level']
            for loc, fn in (('isis', calculate_isis_differential), ('godstow', calculate_godstow_differential),
                            ('wallingford', calculate_wallingford_differential)):
                try:
                    out[loc] = _to_utc(fn(levels))['differential']
                except Exception as exc:
                    print(f"  [step layer] no {loc} differential for the jump triggers ({exc})")
        except Exception as exc:
            print(f"  [step layer] river-level fetch for the jump triggers failed ({exc})")
        _cache['levels'] = out
    return _cache['levels']


def iffley_upstream_level() -> Optional[pd.Series]:
    """Iffley Lock upstream stage (m), last ~4 weeks, for the Black-flag indicator."""
    _all_differentials()
    return _cache.get('iffley_upstream')


def step_forecast(location: str, frame: pd.DataFrame, members_df: pd.DataFrame, rain_df: pd.DataFrame,
                  total: Optional[np.ndarray], models_dir: Path):
    """(stepped members, stepped outcomes, flag-band outlook, triggers seen); Nones without parameters."""
    from ..config import get_live_flag_thresholds
    from .step_layer import apply_live
    t0 = members_df.index[0]
    gauges = [g for g in TRAINING_GAUGES[location] if g in frame.columns]
    level_hist = frame['differential'].loc[:t0].to_numpy()[-49:]
    rain_hist = frame[gauges].clip(lower=0).mean(axis=1).fillna(0.0).loc[:t0].to_numpy()[-24:]
    grid = pd.date_range(t0 - pd.Timedelta(hours=11), t0, freq='1h')
    neighbours = {loc: ser.reindex(grid).to_numpy() for loc, ser in _all_differentials().items() if loc != location}
    out = apply_live(location, level_hist, rain_hist, members_df.to_numpy().T, rain_df.to_numpy().T, total, t0,
                     get_live_flag_thresholds(location), models_dir, neighbour_hists=neighbours)
    if out is None:
        print(f"  [step layer] no parameters for {location}; no stepped copy")
        return None, None, None, None
    members_out = pd.DataFrame(out.members.T, index=members_df.index, columns=members_df.columns)
    o = out.outlook
    print(f"  [step layer] jumps in the last 3 h: {out.triggers}")
    if o:
        w = o['windows']
        print(f"  [step layer] flag now {o['current_flag']}; change up today {w['today']['up']:.0%} / by tomorrow "
              f"{w['tomorrow']['up']:.0%}, down {w['today']['down']:.0%} / {w['tomorrow']['down']:.0%}")
    return members_out, out.total, o, out.triggers


def forecast_rain_gauges(location: str) -> List[str]:
    return list(TRAINING_GAUGES[location])
