"""Farmoor flow fallbacks (16 Nov 2026): saved series when both EA feeds fail, the gauge's gaps estimated
from the differentials, and the previous forecast held (marked stale) when neither is available."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from flag_predictor.data import api  # noqa: E402
from flag_predictor.prediction import farmoor_fallback as ff, hybrid_live as hl  # noqa: E402

MODELS = ROOT / 'models'


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(hl, '_all_differentials', lambda: {})
    monkeypatch.setitem(hl._cache, 'farmoor_gauges', (None, None))     # the other gauges silent too, unless a test says


def _merged(gap_h: float, rise: float = 0.0, t0='2026-11-16 10:00'):
    """60 days at a steady 4 m3/s and differential 0.1, the differential rising by ``rise`` over the
    last ``gap_h`` hours, during which the flow gauge is silent."""
    t0 = pd.Timestamp(t0, tz='UTC')
    idx = pd.date_range(t0 - pd.Timedelta(days=60), t0, freq='1h')
    in_gap = idx > t0 - pd.Timedelta(hours=gap_h)
    d = pd.Series(0.1, index=idx)
    d[in_gap] = 0.1 + np.linspace(0, rise, in_gap.sum())
    flow = pd.Series(4.0, index=idx)
    flow[in_gap] = np.nan
    return pd.DataFrame({'differential': d, 'flow_m3s_Farmoor': flow}, index=idx)


def test_fresh_flow_unchanged():
    m = _merged(0)
    f, since = hl._live_flow(m, m.index, 'godstow', MODELS)
    assert since is None and (f == 4.0).all()


def test_short_gap_forward_filled():
    m = _merged(4, rise=0.3)
    f, since = hl._live_flow(m, m.index, 'godstow', MODELS)
    assert since is None and (f == 4.0).all()


def test_long_gap_estimated_from_differential():
    m = _merged(72, rise=0.4)       # Godstow 0.1 -> 0.5: well into the rising part of the map
    f, since = hl._live_flow(m, m.index, 'godstow', MODELS)
    assert since == m['flow_m3s_Farmoor'].last_valid_index()
    assert f.notna().all()
    assert f.iloc[-1] > 8.0          # follows the rise
    assert f.loc[since:].is_monotonic_increasing
    # A flat differential gives back (about) the last reading.
    f, _ = hl._live_flow(_merged(72), m.index, 'godstow', MODELS)
    assert f.iloc[-1] == pytest.approx(4.0)


def test_no_flow_and_no_differential_raises():
    m = _merged(72)
    m.loc[m.index > m.index[-1] - pd.Timedelta(hours=40), 'differential'] = np.nan
    with pytest.raises(hl.FlowUnavailable):
        hl._live_flow(m, m.index, 'godstow', MODELS)
    with pytest.raises(hl.FlowUnavailable):
        hl._live_flow(m.drop(columns='flow_m3s_Farmoor'), m.index, 'godstow', MODELS)


def _other_gauges(index, flows=True):
    rise = np.linspace(0, 0.5, len(index))
    levels = pd.DataFrame({g: 0.5 + rise for g in ff.UP}, index=index)
    return levels, (pd.DataFrame({g: 10 + 40 * rise for g in ff.DOWN}, index=index) if flows else None)


def test_other_gauges_come_before_the_differential(monkeypatch):
    m = _merged(72)                                     # flat differential, rising gauges
    monkeypatch.setitem(hl._cache, 'farmoor_gauges', _other_gauges(m.index))
    f, since = hl._live_flow(m, m.index, 'godstow', MODELS)
    assert f.attrs['estimated_from'] == 'other river gauges'
    assert f.notna().all() and (f.loc[:since] == 4.0).all()
    assert abs(np.log(f.loc[f.index > since].iloc[8] / 4.0)) < 0.35      # starts from the last reading


def test_carried_forward_readings_are_not_taken_for_measurements(monkeypatch):
    m = _merged(72)
    feed = m['flow_m3s_Farmoor'].copy()                 # what the gauge sent: nothing for 72 h
    m['flow_m3s_Farmoor'] = feed.ffill()                # what the data pipeline hands over
    monkeypatch.setitem(hl._cache, 'flow', feed)
    monkeypatch.setitem(hl._cache, 'farmoor_gauges', _other_gauges(m.index))
    got = hl._only_measured_flow(m)
    pd.testing.assert_series_equal(got['flow_m3s_Farmoor'], feed)
    f, since = hl._live_flow(got, m.index, 'godstow', MODELS)
    assert since == feed.last_valid_index() and f.attrs['estimated_from'] == 'other river gauges'
    monkeypatch.setitem(hl._cache, 'flow', None)        # no feed to check against: left as it is
    assert hl._only_measured_flow(m)['flow_m3s_Farmoor'].notna().all()


def test_page_is_told_what_stands_in_for_farmoor():
    frame = pd.DataFrame({'flow_m3s_Farmoor': [4.0, 6.04]}, index=pd.date_range('2026-12-01', periods=2, freq='1h', tz='UTC'))
    assert hl._flow_estimate(frame) is None
    frame.attrs.update(flow_estimated_since=frame.index[0], flow_estimated_from='other river gauges')
    assert hl._flow_estimate(frame) == {'value': 6.0, 'from': 'other river gauges', 'since': '2026-12-01T00:00:00'}


def test_failed_gauge_drops_to_the_next_group(monkeypatch):
    m = _merged(72)
    levels, flows = _other_gauges(m.index)
    p = ff.load(MODELS)
    assert ff.estimate(m['flow_m3s_Farmoor'], levels, flows, p)[1] == 'both'
    assert ff.estimate(m['flow_m3s_Farmoor'], levels, None, p)[1] == 'up'
    assert ff.estimate(m['flow_m3s_Farmoor'], levels.drop(columns='0190TH'), flows, p)[1] == 'down'
    levels.iloc[-12:, 0] = np.nan                       # silent for 12 h
    assert ff.estimate(m['flow_m3s_Farmoor'], levels, flows, p)[1] == 'down'
    assert ff.estimate(m['flow_m3s_Farmoor'], levels, None, p) == (None, None)


def test_never_read_farmoor_still_estimated(monkeypatch):
    m = _merged(72).assign(flow_m3s_Farmoor=np.nan)
    monkeypatch.setitem(hl._cache, 'farmoor_gauges', _other_gauges(m.index))
    f, since = hl._live_flow(m, m.index, 'godstow', MODELS)
    assert np.isfinite(f.iloc[-1]) and since == m.index[0]


def test_both_feeds_fail_uses_saved(tmp_path, monkeypatch):
    path = tmp_path / 'farmoor_flow_recent.csv'
    monkeypatch.setattr(api, 'RECENT_FLOW_FILE', path)
    api._FLOW_CACHE.clear()
    idx = pd.date_range('2026-11-16 08:00', periods=9, freq='15min', tz='UTC')
    good = pd.DataFrame({'flow_m3s_Farmoor': np.arange(9.0)}, index=idx)
    monkeypatch.setattr(api, '_fetch_qualified_farmoor_flow', lambda verbose, days: pd.DataFrame())
    monkeypatch.setattr(api, '_fetch_live_farmoor_flow', lambda verbose=True, days=28: good.copy())
    api.fetch_flow_data(verbose=False)
    assert path.exists()
    saved_before = path.read_text()

    api._FLOW_CACHE.clear()
    monkeypatch.setattr(api, '_fetch_live_farmoor_flow', lambda verbose=True, days=28: pd.DataFrame())
    out = api.fetch_flow_data(verbose=False)
    assert out.attrs.get('source') == 'saved'
    assert out.index[-1] == pd.Timestamp('2026-11-16 10:00')
    assert api._FLOW_CACHE == {}          # a fallback is not cached: the next call retries the EA
    assert path.read_text() == saved_before


def test_held_payload_marked_stale(tmp_path, monkeypatch):
    import generate_all_location_figures as gen
    prev = {'generated_at': '2026-11-16T10:20:00Z', 'location_order': ['isis', 'godstow'],
            'locations': {'isis': {'key': 'isis', 'stale': False}, 'godstow': {'key': 'godstow', 'stale': False}}}
    (tmp_path / 'forecast_data.json').write_text(json.dumps(prev))
    monkeypatch.setattr(gen, 'HELD_REASONS', {'godstow': ('flow', 'no Farmoor flow')})
    fresh = {'isis': {'key': 'isis', 'stale': False}}
    gen.write_forecast_bundle(tmp_path, dict(fresh), ['godstow'])
    out = json.loads((tmp_path / 'forecast_data.json').read_text())['locations']
    assert out['isis'] == fresh['isis']
    assert out['godstow']['stale'] is True
    assert out['godstow']['held'] == {'kind': 'flow', 'detail': 'no Farmoor flow', 'since': '2026-11-16T10:20:00Z'}

    # Held again next run: keeps the original "since".
    gen.write_forecast_bundle(tmp_path, dict(fresh), ['godstow'])
    out = json.loads((tmp_path / 'forecast_data.json').read_text())['locations']
    assert out['godstow']['held']['since'] == '2026-11-16T10:20:00Z'


def test_live_feed_down_archive_topped_up_with_saved(tmp_path, monkeypatch):
    """2 Dec 2026: live feed 503, Hydrology archive 17 days behind; the saved series fills the rest."""
    path = tmp_path / 'farmoor_flow_recent.csv'
    monkeypatch.setattr(api, 'RECENT_FLOW_FILE', path)
    api._FLOW_CACHE.clear()
    saved_idx = pd.date_range('2026-11-10 00:00', '2026-12-02 14:00', freq='1h')
    pd.DataFrame({'flow_m3s_Farmoor': 12.0}, index=saved_idx.rename('time')).to_csv(path)
    before = path.read_text()
    arch_idx = pd.date_range('2026-11-01 00:00', '2026-11-15 09:30', freq='15min')   # naive, as the archive gives
    archive = pd.DataFrame({'flow_m3s_Farmoor': 5.0}, index=arch_idx)
    monkeypatch.setattr(api, '_fetch_qualified_farmoor_flow', lambda verbose, days: archive.copy())
    monkeypatch.setattr(api, '_fetch_live_farmoor_flow', lambda verbose=True, days=28: pd.DataFrame())
    out = api.fetch_flow_data(verbose=False)
    assert out.index[-1] == pd.Timestamp('2026-12-02 14:00')
    assert out.index.is_monotonic_increasing and not out.index.has_duplicates
    assert (out.loc[:'2026-11-15 09:30', 'flow_m3s_Farmoor'] == 5.0).all()     # archive kept where it has data
    assert (out.loc['2026-11-15 10:00':, 'flow_m3s_Farmoor'] == 12.0).all()
    assert path.read_text() == before                                          # nothing newer: file untouched


def test_failed_ea_series_tried_again(monkeypatch):
    calls = {}

    def fake(url, session=None):
        calls[url] = calls.get(url, 0) + 1
        if url == 'od' and calls[url] == 1:
            raise RuntimeError('503')
        return {'items': [url]}
    monkeypatch.setattr(api, '_fetch_ea_readings_json', fake)
    out = api._fetch_many([('od', 'osney_downstream'), ('iu', 'iffley_upstream')], verbose=False,
                          second_try_after_s=0)
    assert out == {'osney_downstream': {'items': ['od']}, 'iffley_upstream': {'items': ['iu']}}
    assert calls == {'od': 2, 'iu': 1}
    calls.clear()
    monkeypatch.setattr(api, '_fetch_ea_readings_json', lambda url, session=None: (_ for _ in ()).throw(RuntimeError('503')))
    out = api._fetch_many([('od', 'osney_downstream')], verbose=False, second_try_after_s=0)
    assert isinstance(out['osney_downstream'], RuntimeError)                  # still failing: reported as before
