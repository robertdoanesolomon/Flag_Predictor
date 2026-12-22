"""Structural checks for the flow-network model (models/flow_network.py) and its live inputs."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from flag_predictor.models import flow_inputs, flow_network as fn  # noqa: E402
from flag_predictor.prediction import flow_live  # noqa: E402

N, S, K = len(fn.NODE_NAMES), len(fn.STRETCHES), len(fn.CURVE_KNOTS)


def model(seed=0, n_features=9):
    torch.manual_seed(seed)
    m = fn.FlowNetwork(n_features, [-0.15] * S, [1.2, 1.4, 2.6], hidden=16)
    with torch.no_grad():
        for p in m.head.parameters():
            p.add_(0.5 * torch.randn_like(p))           # not the untrained, near-constant state
    return m.eval()


def inputs(B=6, rain_scale=1.0, recent=1.0, seed=1):
    g = torch.Generator().manual_seed(seed)
    q0 = torch.rand(B, N, generator=g) * 20 + 1
    reach = q0 @ torch.from_numpy(fn.FEED_MATRIX).T
    curve = torch.linspace(-0.05, 1.0, K)[None, None].expand(B, S, K) + 0.1 * torch.randn(B, S, K, generator=g)
    return dict(x=torch.randn(B, N, 9, generator=g), rain=torch.rand(B, fn.N_STEP, N, generator=g) * 2 * rain_scale,
                season=torch.zeros(B, fn.N_STEP), rain24=torch.rand(B, N, generator=g) * 8 * recent,
                rain168=torch.rand(B, N, generator=g) * 25 * recent, q0=q0, reach0=reach,
                ratio0=torch.zeros(B, S), z24=torch.log(reach), d0=torch.rand(B, S, generator=g) * 0.5,
                d24=torch.rand(B, S, generator=g) * 0.5, recent=curve)


class FlowNetworkTests(unittest.TestCase):
    def test_more_rain_never_lowers_any_stretch(self):
        for seed in range(4):
            m, b = model(seed), inputs(seed=seed)
            more = dict(b, rain=b['rain'] * (1 + torch.rand_like(b['rain'])))
            with torch.no_grad():
                a, q1 = m(**b)
                c, q2 = m(**more)
            self.assertGreaterEqual(float((q2 - q1).min()), -1e-3)
            self.assertGreaterEqual(float((c - a).min()), -1e-4)

    def test_starts_at_the_observed_differential(self):
        h = fn.to_hourly(np.array([0.3, -0.05]), np.full((2, fn.N_STEP), 0.1))
        self.assertEqual(h.shape, (2, 241))
        np.testing.assert_allclose(h[:, 0], [0.3, -0.05])
        # and there is no jump away from it: with steady flow the first step is a fraction of the offset
        m, b = model(), inputs(rain_scale=0.0, recent=0.0)
        with torch.no_grad():
            d, _ = m(**b)
        self.assertLess(float((d[:, 0] - b['d0']).abs().max()), 0.15)

    def test_flow_cannot_rise_without_water(self):
        m, b = model(), inputs(rain_scale=0.0, recent=0.0)
        with torch.no_grad():
            _, q = m(**b)
        full = torch.cat([b['q0'][:, None], q], 1)
        self.assertLessEqual(float((full[:, 1:] - full[:, :-1]).max()), 1e-3)

    def test_each_stretch_only_feels_rain_upstream_of_it(self):
        m, b = model(), inputs()
        i, g, w = (fn.STRETCHES.index(s) for s in ('isis', 'godstow', 'wallingford'))
        wetter = lambda names: dict(b, rain=b['rain'] * torch.tensor(  # noqa: E731
            [3.0 if n in names else 1.0 for n in fn.NODE_NAMES]))
        with torch.no_grad():
            a = m(**b)[0]
            cherwell, lower = m(**wetter(['cherwell']))[0], m(**wetter(['ock', 'thame']))[0]
        np.testing.assert_allclose(cherwell[..., g], a[..., g], atol=1e-6)
        self.assertGreater(float((cherwell[..., i] - a[..., i]).max()), 0)
        np.testing.assert_allclose(lower[..., [i, g]], a[..., [i, g]], atol=1e-6)
        self.assertGreater(float((lower[..., w] - a[..., w]).max()), 0)

    def test_recent_curve_follows_a_moved_gauge(self):
        rng = np.random.default_rng(0)
        z = 3 + 0.5 * np.sin(np.arange(24 * 200) / 200) + 0.02 * rng.standard_normal(24 * 200)
        base = np.linspace(0, 1, K)
        d = np.interp(z, fn.CURVE_KNOTS, base)
        d[24 * 60:] -= 0.06                                   # the datum moves
        out, _ = fn.recent_offsets(z, d, base)
        k = int(np.argmin(np.abs(fn.CURVE_KNOTS - 3)))
        self.assertLess(abs(out[24 * 59, k]), 0.01)
        self.assertAlmostEqual(out[-1, k], -0.06, delta=0.012)

    def test_state_carried_between_runs_matches_one_long_run(self):
        rng = np.random.default_rng(1)
        z, d, base = 3 + rng.standard_normal(900) * 0.3, rng.random(900), np.linspace(0, 1, K)
        full, _ = fn.recent_offsets(z, d, base)
        _, st = fn.recent_offsets(z[:500], d[:500], base, keep=False)
        last, _ = fn.recent_offsets(z[500:], d[500:], base, st, keep=False)
        np.testing.assert_allclose(last, full[-1], atol=1e-6)
        rain, season = rng.random((900, N)) * (rng.random((900, 1)) < 0.1), np.zeros(900)
        w = fn.wetness_index(rain, season)
        half = w[499].astype(float)
        cont = fn.wetness_index(rain[500:], season[500:], (half[:, :-1].T, half[:, -1]))
        np.testing.assert_allclose(cont[-1], w[-1], atol=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 's.json'
            t = pd.Timestamp('2026-12-01', tz='UTC')
            flow_live.write_state(p, t, (half[:, :-1].T, half[:, -1]), [st] * S)
            back = flow_live.read_state(p)
        self.assertEqual(back['time'], t)
        np.testing.assert_allclose(back['recent'][0][0], st[0], atol=1e-5)

    def test_over_reading_gauge_is_dropped(self):
        idx = pd.date_range('2024-11-01', periods=24 * 30, freq='1h', tz='UTC')
        rng = np.random.default_rng(2)
        rain = pd.DataFrame({g: np.where(rng.random(len(idx)) < 0.1, 1.0, 0.0) for g in
                             ('Grimsbury', 'Byfield', 'Bicester', 'Chipping', 'Bourton')}, index=idx)
        rain.loc[idx[240:], 'Grimsbury'] = rain.loc[idx[240:], 'Grimsbury'] * 8 + 0.3
        out = fn.drop_over_reading(rain)
        self.assertGreater(out['Grimsbury'].iloc[24 * 14:].isna().mean(), 0.9)
        self.assertEqual(int(out['Byfield'].isna().sum()), 0)

    def test_starting_flows_survive_missing_gauges(self):
        idx = pd.date_range('2026-11-01', periods=200, freq='1h', tz='UTC')
        Q = pd.DataFrame({c: 5.0 for c in flow_inputs.LIVE_FLOWS}, index=idx)
        L = pd.DataFrame({'1238TH': 1.6, '1790TH': 0.4}, index=idx)
        p = {'evenlode': {'cols': ['stage6', 'worsham'], 'coef': [0.5, 0.5], 'intercept': 1.0},
             'cherwell': {'cols': ['islip', 'farmoor'], 'coef': [0.5, 0.5], 'intercept': 0.5},
             'ock': {'stage': [0.0, 1.0], 'log_flow': [-1.0, 2.0]}, 'thame_over_ock': 1.8}
        Q[['CherwellOx', 'Wheatley', 'Worsham']] = np.nan
        q = flow_inputs.starting_flows(Q, L, p).iloc[-1]
        self.assertTrue(np.isfinite(q).all() and (q > 0).all())


    def test_retrained_half_undoes_the_input_offset_and_keeps_members_apart(self):
        from unittest import mock
        from flag_predictor.config import model_input_offset
        from flag_predictor.prediction import hybrid_live as hl
        t0 = pd.Timestamp('2026-12-01', tz='UTC')
        frame = pd.DataFrame({'differential': 0.2}, index=pd.date_range(end=t0, periods=50, freq='1h'))
        fut = pd.date_range(t0 + pd.Timedelta(hours=1), periods=hl.HORIZON, freq='1h')
        rain = pd.DataFrame({f'Osney_member_{i}': float(i) for i in range(3)}, index=fut)
        seen = []

        def paths(names, location, history, r, models_dir, extra):        # the start it was given, plus the member's rain
            seen.append(float(history['differential'].iloc[-1]))
            return np.concatenate([np.zeros((len(r), 1)), r], 1) + seen[-1]

        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(hl.retrained_members('isis', frame, ['member_0'], Path(tmp), Path(tmp)))
            (Path(tmp) / 'redesign_hybrid_srh26_isis.pt').touch()
            with mock.patch.object(hl, 'rain_forecast', lambda n: rain), \
                    mock.patch.object(hl, 'batch_paths', paths), \
                    mock.patch.object(hl, 'variant_extra', lambda *a: None):
                out = hl.retrained_members('isis', frame, ['member_0', 'member_2'], Path(tmp), Path(tmp))
        self.assertAlmostEqual(seen[0], 0.2 + model_input_offset('isis'))
        self.assertAlmostEqual(out['member_0'].iloc[0], 0.2)
        self.assertAlmostEqual(out['member_2'].iloc[5] - out['member_0'].iloc[5], 2.0)

    def test_one_pass_gives_the_same_paths_as_a_pass_per_member(self):
        from flag_predictor.models.candidates import batch_paths, ensemble_predictor
        from flag_predictor.prediction import hybrid_live as hl
        rng = np.random.default_rng(3)
        idx = pd.date_range(end='2026-12-01', periods=24 * 60, freq='1h', tz='UTC')
        gauges = hl.TRAINING_GAUGES['godstow']
        h = pd.DataFrame(rng.random((len(idx), len(gauges))) * (rng.random((len(idx), 1)) < 0.1), index=idx, columns=gauges)
        h.insert(0, 'differential', 0.2 + 0.1 * np.sin(np.arange(len(idx)) / 50))
        h['flow_m3s_Farmoor'] = 12.0
        fut = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=hl.HORIZON, freq='1h')
        fc = pd.DataFrame({f'{g}_member_{i}': rng.random(hl.HORIZON) * i for g in gauges[:-1] for i in range(3)}, index=fut)
        members = [f'member_{i}' for i in range(3)]
        models = Path(__file__).resolve().parents[1] / 'models'
        names = ['hybrid_srh26', 'hybrid_srh26_s1']
        extra = pd.DataFrame({'soil_vwc': 35.0}, index=idx)
        got = batch_paths(names, 'godstow', h, np.nanmean(hl.member_rain(fc, gauges, fut, members), 1), models, extra)
        one = ensemble_predictor(names, 'godstow', models_dir=models, extra_features=extra)
        for i, m in enumerate(members):
            want = one(h, fc[[c for c in fc if c.endswith(m)]].rename(columns=lambda c: c.rsplit('_member_', 1)[0]))
            np.testing.assert_allclose(got[i], want, atol=1e-5)

    def test_tributary_rain_matches_node_rain_with_a_gauge_missing(self):
        rng = np.random.default_rng(4)
        fut = pd.date_range('2026-12-01', periods=fn.HORIZON, freq='1h', tz='UTC')
        gauges = [g for n in fn.NODES.values() for g in n.gauges]
        fc = pd.DataFrame({f'{g}_member_{i}': rng.random(fn.HORIZON) for g in dict.fromkeys(gauges) for i in range(2)}, index=fut)
        fc = fc.drop(columns=['Stanford_member_1', 'Abingdon_member_1'])       # the Ock's: member 1 uses the overall mean
        fc.iloc[5:9] = np.nan
        names, got = flow_live.members_by_tributary(fc, fut, 3)
        self.assertEqual(names, ['member_0', 'member_1'])
        for i, m in enumerate(names):
            r = fc[[c for c in fc if c.endswith(m)]].rename(columns=lambda c: c.rsplit('_member_', 1)[0]).fillna(0.0)
            np.testing.assert_allclose(got[i], fn.node_rain(r).to_numpy().reshape(fn.N_STEP, fn.STEP_H, -1).sum(1))

if __name__ == '__main__':
    unittest.main()
