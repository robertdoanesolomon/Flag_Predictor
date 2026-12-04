"""Checks for the flag-alert rules (push/alerts.py)."""

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'push'))

from alerts import decide  # noqa: E402

NOW = datetime(2026, 2, 12, 7, 0, tzinfo=timezone.utc)


def bundle(flag='red', down_today=0.0, down_tom=0.0, stale=False, black=None, age_h=0.5):
    loc = {'stale': stale,
           'official_flag': {'flag': flag, 'label': flag.title()},
           'official_outlook': {'current_flag': flag,
                                'windows': {'today': {'up': 0.0, 'down': down_today}, 'tomorrow': {'up': 0.0, 'down': down_tom}},
                                'up': None,
                                'down': {'flag': 'amber', 'when': {'median_time': '2026-02-13T10:00:00+00:00'}}}}
    if black is not None:
        loc['black'] = black
    return {'generated_at': (NOW - timedelta(hours=age_h)).isoformat(), 'locations': {'isis': loc}}


class AlertTests(unittest.TestCase):
    def test_likely_change_once_then_today(self):
        msgs, st = decide(bundle(down_tom=0.8), {'isis': {'flag': 'red', 'sent': []}}, NOW)
        self.assertEqual(len(msgs), 1)
        self.assertIn('Likely down to Amber by the end of tomorrow (80%)', msgs[0]['body'])
        self.assertIn('Probably mid-morning tomorrow', msgs[0]['body'])
        msgs, st = decide(bundle(down_tom=0.85), st, NOW)            # same forecast an hour later: quiet
        self.assertEqual(msgs, [])
        msgs, st = decide(bundle(down_today=0.8, down_tom=0.9), st, NOW)   # now today too: one more
        self.assertEqual(len(msgs), 1)
        self.assertIn('Likely down to Amber today (80%)', msgs[0]['body'])
        msgs, st = decide(bundle(down_today=0.85, down_tom=0.9), st, NOW)
        self.assertEqual(msgs, [])

    def test_down_needs_70_percent_at_the_isis(self):
        self.assertEqual(decide(bundle(down_tom=0.65), {'isis': {'flag': 'red', 'sent': []}}, NOW)[0], [])
        self.assertEqual(len(decide(bundle(down_tom=0.72), {'isis': {'flag': 'red', 'sent': []}}, NOW)[0]), 1)

    def test_reset_after_the_chance_drops(self):
        _, st = decide(bundle(down_tom=0.8), {'isis': {'flag': 'red', 'sent': []}}, NOW)
        _, st = decide(bundle(down_tom=0.5), st, NOW)                # hovering: no reset
        self.assertEqual(decide(bundle(down_tom=0.8), st, NOW)[0], [])
        _, st = decide(bundle(down_tom=0.1), st, NOW)                # dropped well below
        self.assertEqual(len(decide(bundle(down_tom=0.8), st, NOW)[0]), 1)

    def test_flag_change_and_first_run(self):
        msgs, st = decide(bundle(flag='red'), {}, NOW)               # first run: just remember
        self.assertEqual(msgs, [])
        _, st = decide(bundle(flag='red', down_tom=0.8), st, NOW)
        self.assertTrue(st['isis']['sent'])
        msgs, st = decide(bundle(flag='amber'), st, NOW)       # the change itself: sent by the Worker
        self.assertEqual(msgs, [])
        self.assertEqual(st['isis'], {'flag': 'amber', 'sent': [], 'up_top': None, 'open': []})

    def test_estimated_start(self):
        def est_bundle(hours, up):
            b = bundle(flag='green')
            loc = b['locations']['isis']
            oo = loc['official_outlook']
            oo['down'] = None
            oo['windows']['tomorrow']['up'] = up
            oo['up'] = {'flag': 'light_blue', 'when': None, 'split': {'light_blue': up}}
            loc['estimated'] = {'from': 'godstow', 'hours': hours, 'confident': hours <= 120}
            return b
        fresh = {'isis': {'flag': 'green', 'sent': []}}
        self.assertEqual(decide(est_bundle(48, 0.65), fresh, NOW)[0], [])          # 65%: below the 70% bar
        msgs, _ = decide(est_bundle(200, 0.75), fresh, NOW)                        # 8 days: still sent
        self.assertEqual(len(msgs), 1)
        self.assertIn('Estimated from Godstow', msgs[0]['body'])
        self.assertEqual(decide(est_bundle(260, 0.95), fresh, NOW)[0], [])         # over 10 days: none

    def test_recall_once_when_the_chance_collapses(self):
        msgs, st = decide(bundle(down_tom=0.8), {'isis': {'flag': 'red', 'sent': []}}, NOW)
        self.assertEqual(len(msgs), 1)
        msgs, st = decide(bundle(down_tom=0.2), st, NOW)             # dropped, but not below 10%
        self.assertEqual(msgs, [])
        msgs, st = decide(bundle(down_tom=0.03), st, NOW)            # collapsed: one recall
        self.assertEqual(len(msgs), 1)
        self.assertIn('Amber no longer expected by the end of tomorrow (now under 5%)', msgs[0]['body'])
        self.assertEqual(decide(bundle(down_tom=0.02), st, NOW)[0], [])   # only once

    def test_no_recall_after_the_window_or_a_flag_change(self):
        _, st = decide(bundle(down_tom=0.8), {'isis': {'flag': 'red', 'sent': []}}, NOW)
        later = NOW + timedelta(days=3)
        b = bundle(down_tom=0.0)
        b['generated_at'] = later.isoformat()
        self.assertEqual(decide(b, st, later)[0], [])                 # window over
        _, st = decide(bundle(down_tom=0.8), {'isis': {'flag': 'red', 'sent': []}}, NOW)
        self.assertEqual(decide(bundle(flag='amber', down_tom=0.0), st, NOW)[0], [])   # it happened

    def test_stale_or_old_bundle_sends_nothing_new(self):
        self.assertEqual(decide(bundle(down_tom=0.9, stale=True), {'isis': {'flag': 'red', 'sent': []}}, NOW)[0], [])
        self.assertEqual(decide(bundle(down_tom=0.9, age_h=5), {'isis': {'flag': 'red', 'sent': []}}, NOW)[0], [])

    def test_unclear_destination_gives_the_split(self):
        b = bundle(flag='dark_blue')
        oo = b['locations']['isis']['official_outlook']
        oo['windows']['tomorrow']['up'] = 0.7
        oo['down'] = None
        oo['up'] = {'flag': 'amber', 'when': None, 'split': {'amber': 0.4, 'red': 0.3}}
        msgs, _ = decide(b, {'isis': {'flag': 'dark_blue', 'sent': []}}, NOW)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]['body'], '⬆️ Likely to go up by the end of tomorrow (70%): 🟠 Amber 40%, 🔴 Red 30%.')
        oo['up']['split'] = {'amber': 0.6, 'red': 0.1}                 # 86% agree on Amber: named
        msgs, _ = decide(b, {'isis': {'flag': 'dark_blue', 'sent': []}}, NOW)
        self.assertEqual(msgs[0]['body'], '⬆️ 🟠 Likely up to Amber by the end of tomorrow (70%).')

    def test_escalation_to_a_higher_flag(self):
        b = bundle(flag='green')
        oo = b['locations']['isis']['official_outlook']
        oo['down'] = None
        oo['windows']['tomorrow']['up'] = 0.85
        oo['up'] = {'flag': 'light_blue', 'when': None,
                    'split': {'light_blue': 0.45, 'dark_blue': 0.2, 'amber': 0.1, 'red': 0.05}}
        msgs, st = decide(b, {'isis': {'flag': 'green', 'sent': []}}, NOW)
        self.assertIn('Likely to go up by the end of tomorrow (85%): 🔷 Light Blue 45%, 🔵 Dark Blue 20%, 🟠 Amber 10%, 🔴 Red 5%', msgs[0]['body'])
        self.assertEqual(decide(b, st, NOW)[0], [])                       # same forecast: quiet
        oo['windows']['tomorrow']['up'] = 0.9
        oo['up']['split'] = {'light_blue': 0.1, 'dark_blue': 0.1, 'amber': 0.2, 'red': 0.5}   # Amber or higher 70%
        msgs, st = decide(b, st, NOW)
        self.assertEqual([m['body'] for m in msgs], ['⬆️ 🟠 Now likely up to Amber by the end of tomorrow (70%).'])
        self.assertEqual(decide(b, st, NOW)[0], [])
        oo['up']['split'] = {'amber': 0.2, 'red': 0.7}
        msgs, st = decide(b, st, NOW)
        self.assertEqual([m['body'] for m in msgs], ['⬆️ 🔴 Now likely up to Red by the end of tomorrow (70%).'])

    def test_rounded_to_5_percent_like_the_website(self):
        def up_bundle(up):
            b = bundle(flag='green')
            oo = b['locations']['isis']['official_outlook']
            oo['down'] = None
            oo['windows']['tomorrow']['up'] = up
            oo['up'] = {'flag': 'light_blue', 'when': None, 'split': {'light_blue': up}}
            return b
        fresh = {'isis': {'flag': 'green', 'sent': []}}
        msgs, _ = decide(up_bundle(0.588), fresh, NOW)                  # shown as 60%: sent
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]['title'], 'Isis Flag')
        self.assertTrue(msgs[0]['body'].startswith('⬆️ 🔷 Possibly up to Light Blue by the end of tomorrow (60%)'))
        self.assertEqual(decide(up_bundle(0.574), fresh, NOW)[0], [])   # shown as 55%: not sent
        self.assertEqual(len(decide(up_bundle(0.575), fresh, NOW)[0]), 1)   # half rounds up, as on the page
        # recall at "now 10%" would contradict itself: it waits until the page shows 5% or less
        _, st = decide(bundle(down_tom=0.8), {'isis': {'flag': 'red', 'sent': []}}, NOW)
        self.assertEqual(decide(bundle(down_tom=0.09), st, NOW)[0], [])
        msgs, _ = decide(bundle(down_tom=0.07), st, NOW)
        self.assertIn('(now 5%)', msgs[0]['body'])

    def test_black(self):
        bk = {'black_now': False, 'level_m': 0.39, 'windows': {'today': 0.2, 'tomorrow': 0.65},
              'when': {'median_time': '2026-02-12T11:00:00+00:00'}}
        msgs, st = decide(bundle(black=bk), {'isis': {'flag': 'red', 'sent': []}}, NOW)
        self.assertEqual(len(msgs), 1)
        self.assertIn('Possibly to go Black by the end of tomorrow (65%)', msgs[0]['body'])
        low = dict(bk, windows={'today': 0.2, 'tomorrow': 0.55})              # 55%: below the 60% line
        self.assertEqual(decide(bundle(black=low), {'isis': {'flag': 'red', 'sent': []}}, NOW)[0], [])
        self.assertIn('0.39 m', msgs[0]['body'])
        self.assertIn('If so, probably mid-morning today', msgs[0]['body'])
        self.assertEqual(decide(bundle(black=bk), st, NOW)[0], [])
        grey = decide(bundle(flag='grey', black=bk), {'isis': {'flag': 'grey', 'sent': []}}, NOW)[0]
        self.assertEqual(len(grey), 1)                    # Grey: the river at Black level, not a Black flag
        self.assertTrue(grey[0]['body'].startswith('⚪ Grey flag, but Iffley Lock possibly at Black-flag level by the end of tomorrow (65%): now 0.39 m.'))
        self.assertNotIn('go Black', grey[0]['body'])
        down = dict(bk, black_now=True)
        grey = decide(bundle(flag='grey', black=down), {'isis': {'flag': 'grey', 'sent': []}}, NOW)[0]
        self.assertIn('Grey flag: Iffley Lock possibly back below Black-flag level', grey[0]['body'])
        self.assertNotIn('Red', grey[0]['body'])
        for f in ('amber', 'dark_blue', 'black'):                             # other flags: no Black alert
            ms = decide(bundle(flag=f, black=bk), {'isis': {'flag': f, 'sent': []}}, NOW)[0]
            self.assertFalse(any('Black' in m['body'] for m in ms), f)


if __name__ == '__main__':
    unittest.main()
