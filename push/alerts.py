"""
Which flag alerts to send after a forecast run (pure logic, no network).

Per stretch (Isis, Godstow), from the main page's bundle (docs/forecast_data.json):

* (the official flag has changed: sent within a minute by the Cloudflare Worker, push/worker)
* the official flag is likely to change: chance >= LIKELY (up) / LIKELY_DOWN[river] (down) today, or by the end of tomorrow
                                                               -> "Flag likely down to Amber by tomorrow (70%) ..."
* escalation: after an "up" alert, a higher flag becomes >= LIKELY (going up can skip a flag)
                                                               -> "Isis Flag" / "Now likely up to Red by tomorrow (70%)"
* recall: after a "likely" alert, the chance of that change by the end of its window falls below RECALL
                                                               -> "Isis Flag" / "Amber no longer expected by the end of tomorrow (now under 5%)."
* Isis only: Black likely by the end of tomorrow (>= LIKELY), or, when Black, likely back to Red. While the
  flag is Grey these say Iffley Lock is at (or back below) Black-flag level instead: OURCs has kept the flag
  Grey at that level (Dec 2020, Sep 2024).

Every chance is rounded to the nearest 5% before it is compared (_r5), as on the website, so an
alert goes out exactly when the page shows the chance at or over the line (59% shows as 60%: sent).

Each "likely" alert is sent once per flag; it can be sent again only after its chance has
dropped below RESET (so a forecast hovering around the threshold does not alert every hour), or
once the flag has changed. Nothing is sent from a stale forecast (gauges offline), one estimated from the
neighbouring stretch for more than 10 days, or an old bundle; one estimated for less needs a 70%+ chance
and says so.
The state between runs is a small JSON object (kept in Cloudflare KV by send_push.py).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

RIVERS = ('isis', 'godstow')
NAMES = {'isis': 'Isis', 'godstow': 'Godstow'}
LIKELY = 0.6          # "up" (and Black) alerts
# "Down" alerts need a higher chance: the model expects a flag to come down a day or so before it
# does. Alert replay (rain that fell, alert_replay_outage.py) over the current flag rules (Isis from
# Nov 2021, 134 changes; Godstow from Sep 2024, 36 changes):
#   Isis down at 60/70/80%: right 81/45, 72/29, 54/11 times; changes down warned 63, 64, 56 of 75
#   Godstow down at 60/70/80%: right 19/17, 18/10, 17/2; warned 16, 15, 15 of 19
# so 70% at the Isis (80% loses 8 warnings there) and 80% at Godstow.
LIKELY_DOWN = {'isis': 0.7, 'godstow': 0.8}
# Forecast started from the neighbouring stretch's estimate (gauges offline): alerts carry on for
# up to ESTIMATED_MAX_H, marked as estimated, but need at least this chance (2025 Isis replay at 70%:
# right 75-80% of the time after 2-10 days offline, against 55-64% at 60%).
LIKELY_ESTIMATED = 0.7
ESTIMATED_MAX_H = 10 * 24
# Recall: once per alert, if a later forecast puts the chance of that change by the end of the alert's
# window below this. Replayed (Isis Nov 2021 -, Godstow Sep 2024 -): at 10% the change then happened
# after 0 of 34 Isis recalls and 1 of 6 Godstow ones; at 30% after a third to a half of them.
RECALL = 0.1
RESET = 0.3
SEVERITY = ['green', 'light_blue', 'blue', 'dark_blue', 'amber', 'red', 'black']
CLEAR = 0.75     # name the destination only when this share of the outcomes that change agree on it
MAX_BUNDLE_AGE_H = 3.0
SITE_URL = 'https://flagpredictor.com/'
UK = ZoneInfo('Europe/London')
EMOJI = {'green': '🟢', 'light_blue': '🔷', 'blue': '🔵', 'dark_blue': '🔵', 'amber': '🟠', 'red': '🔴',
         'black': '⚫', 'grey': '⚪'}
LABELS = {'green': 'Green', 'light_blue': 'Light Blue', 'dark_blue': 'Dark Blue', 'amber': 'Amber',
          'red': 'Red', 'black': 'Black', 'grey': 'Grey'}


def _label(key: Optional[str]) -> str:
    return LABELS.get(key or '', (key or '?').replace('_', ' ').title())


def _r5(p: Optional[float]) -> float:
    """Chance rounded to the nearest 5%, half up, as the website shows it (Math.round(p * 20) / 20)."""
    return math.floor((p or 0.0) * 20 + 0.5) / 20


def _word(p: float) -> str:
    """Same words as the website, set a little cautiously: very likely 90%+, likely 70%+, else possibly."""
    r = _r5(p)
    return 'very likely' if r >= 0.9 else 'likely' if r >= 0.7 else 'possibly'


def _if_so(when: str, p: float) -> str:
    """' Probably mid-morning.' -> ' If so, probably mid-morning.' when the change is only possible."""
    return when.replace(' Probably', ' If so, probably') if when and _word(p) == 'possibly' else when


def _pct(p: float) -> str:
    if p >= 0.95:
        return 'over 95%'
    return f'{round(_r5(p) * 100)}%'


def _pct_low(p: float) -> str:
    return 'under 5%' if p < 0.05 else f'{round(_r5(p) * 100)}%'


def _end_of_day(now: datetime, days_ahead: int) -> str:
    """End of today (0) or tomorrow (1), UK time, as a UTC ISO string."""
    from datetime import timedelta
    d = now.astimezone(UK).date() + timedelta(days=days_ahead + 1)
    return datetime(d.year, d.month, d.day, tzinfo=UK).astimezone(timezone.utc).isoformat()


def _ts(iso: str) -> datetime:
    t = datetime.fromisoformat(iso.replace('Z', '+00:00'))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _when(iso: Optional[str], now: datetime) -> str:
    """' Probably mid-morning tomorrow.' from a UTC time, in UK time."""
    if not iso:
        return ''
    t = _ts(iso).astimezone(UK)
    h = t.hour
    part = ('early morning' if 6 <= h < 9 else 'mid-morning' if 9 <= h < 12 else 'early afternoon' if 12 <= h < 15
            else 'late afternoon' if 15 <= h < 18 else 'in the evening' if 18 <= h < 22 else 'overnight')
    day = 'today' if t.date() == now.astimezone(UK).date() else 'tomorrow'
    return f' Probably {part} {day}.'


ARROW = {'up': '⬆️', 'down': '⬇️'}


def _msg(river: str, body: str, flag: Optional[str] = None, direction: Optional[str] = None) -> dict:
    """An alert; an arrow for the direction and the colour emoji of the flag it is about go in front."""
    # The phone already shows the app's name ("Flag Predictor"), so the title is the stretch and the
    # body drops its "Isis Flag" opening: "Isis Flag" / "Possibly up to Light Blue by the end of tomorrow (60%)."
    title = f'{NAMES[river]} Flag'
    if body.startswith(title):
        rest = body[len(title):].lstrip(':').lstrip()
        body = rest[:1].upper() + rest[1:]
    if flag in EMOJI:
        body = f'{EMOJI[flag]} {body}'
    if direction in ARROW:
        body = f'{ARROW[direction]} {body}'
    return {'river': river, 'title': title, 'body': body, 'url': SITE_URL, 'tag': f'flag-{river}'}


def decide(bundle: dict, state: dict, now: Optional[datetime] = None) -> Tuple[List[dict], dict]:
    """(messages, new state). state: {river: {'flag': key, 'sent': [alert keys]}}."""
    now = now or datetime.now(timezone.utc)
    new_state = {r: dict(v) for r, v in (state or {}).items()}
    msgs: List[dict] = []
    gen = bundle.get('generated_at')
    if not gen or (now - _ts(gen)).total_seconds() / 3600 > MAX_BUNDLE_AGE_H:
        return msgs, new_state
    for river in RIVERS:
        loc = (bundle.get('locations') or {}).get(river)
        off = (loc or {}).get('official_flag')
        if not off or not off.get('flag'):
            continue
        flag = off['flag']
        prev = (state or {}).get(river) or {}
        sent = set(prev.get('sent', []))
        up_top = prev.get('up_top')          # highest flag an "up" alert has said is likely
        open_alerts = list(prev.get('open', []))   # sent alerts that can still be recalled
        if prev.get('flag') and prev['flag'] != flag:
            sent, up_top, open_alerts = set(), None, []   # the change itself is alerted by the Worker; start afresh
        est = loc.get('estimated')
        if est and (est.get('hours') or 0) < 4:
            est = None                       # a gauge a few hours late: treated as normal
        # Gauges offline: nothing from a stale forecast, nor from one estimated from the
        # neighbouring stretch for more than ESTIMATED_MAX_H (too loose to warn on).
        if loc.get('stale') or off.get('forecast_stale') or (est and (est.get('hours') or 0) > ESTIMATED_MAX_H):
            new_state[river] = {'flag': flag, 'sent': sorted(sent), 'up_top': up_top, 'open': open_alerts}
            continue
        n_before = len(msgs)

        floor = LIKELY_ESTIMATED if est else 0.0
        oo = loc.get('official_outlook') or {}
        win = oo.get('windows') or {}
        # Recalls: an alert whose change now looks unlikely by the end of its window.
        today_uk = now.astimezone(UK).date()
        keep = []
        for a in open_alerts:
            until = _ts(a['until'])
            if now >= until:
                continue                                      # its window is over
            d = a['dir']
            which = 'today' if until.astimezone(UK).date() <= today_uk else 'tomorrow'
            p_now = ((win.get(which) or {}).get(d, 0.0) or 0.0) if oo.get(d) else 0.0
            if _r5(p_now) < RECALL:
                tgt = a.get('target')
                what = f'{_label(tgt)} no longer expected' if tgt else f'no longer likely to go {d}'
                when = 'today' if which == 'today' else 'by the end of tomorrow'
                msgs.append(_msg(river, f'{NAMES[river]} Flag: {what} {when} (now {_pct_low(p_now)}).', tgt, d))
                continue
            keep.append(a)
        open_alerts = keep
        for d in ('up', 'down'):
            info = oo.get(d)
            if not info:
                continue
            likely = max(LIKELY_DOWN.get(river, 0.8) if d == 'down' else LIKELY, floor)
            p_today = (win.get('today') or {}).get(d, 0.0) or 0.0
            p_tom = (win.get('tomorrow') or {}).get(d, 0.0) or 0.0
            target = info.get('flag')
            split = {k: v for k, v in (info.get('split') or {}).items() if v > 0}
            total = sum(split.values())
            clear = not split or max(split.values()) / total >= CLEAR
            k_today, k_tom = f'{d}:today', f'{d}:tomorrow'
            if _r5(p_tom) < RESET:
                sent -= {k for k in sent if k.startswith(f'{d}:')}
                if d == 'up':
                    up_top = None
                continue
            when = _when((info.get('when') or {}).get('median_time'), now)
            # chance of getting at least as far as each flag (going up can skip a flag)
            reach = {k: (sum(v for k2, v in split.items() if SEVERITY.index(k2) >= SEVERITY.index(k)))
                     for k in split if k in SEVERITY}
            likely_top = max((k for k, v in reach.items() if _r5(v) >= likely), key=SEVERITY.index, default=None)
            if clear:
                where, emoji = f' to {_label(target)}', target
                detail = ''
            else:                     # e.g. up from Dark Blue: Amber or straight to Red
                where, emoji = '', None
                parts = sorted(split.items(), key=lambda kv: -kv[1])
                detail = ': ' + ', '.join(f'{EMOJI.get(k, "")} {_label(k)} {_pct(v)}'.strip() for k, v in parts if _r5(v) >= 0.05)
            if _r5(p_today) >= likely and k_today not in sent:
                verb = f'{_word(p_today)} {d}' if clear else f'{_word(p_today)} to go {d}'
                when_today = '' if when.endswith('tomorrow.') else when          # a today alert only gives a time today
                msgs.append(_msg(river, f'{NAMES[river]} Flag {verb}{where} today ({_pct(p_today)}){detail}.{_if_so(when_today, p_today)}', emoji, d))
                sent |= {k_today, k_tom}
                open_alerts.append({'dir': d, 'until': _end_of_day(now, 0), 'target': target if clear else None})
                if d == 'up':
                    up_top = likely_top or target
            elif _r5(p_tom) >= likely and k_tom not in sent:
                verb = f'{_word(p_tom)} {d}' if clear else f'{_word(p_tom)} to go {d}'
                msgs.append(_msg(river, f'{NAMES[river]} Flag {verb}{where} by the end of tomorrow ({_pct(p_tom)}){detail}.{_if_so(when, p_tom)}',
                                 emoji, d))
                sent.add(k_tom)
                open_alerts.append({'dir': d, 'until': _end_of_day(now, 1), 'target': target if clear else None})
                if d == 'up':
                    up_top = likely_top or target
            elif (d == 'up' and up_top in SEVERITY and likely_top
                  and SEVERITY.index(likely_top) > SEVERITY.index(up_top) and k_tom in sent):
                # escalation: after an "up" alert, a higher flag has become 60%+ likely
                pr = reach[likely_top]
                msgs.append(_msg(river, f'{NAMES[river]} Flag now {_word(pr)} up to {_label(likely_top)} by the end of tomorrow '
                                        f'({_pct(pr)}).{_if_so(when, pr)}', likely_top, 'up'))
                up_top = likely_top

        bk = loc.get('black') if river == 'isis' else None
        if bk and bk.get('windows') and flag in ('red', 'grey'):     # Black alerts only while the flag is Red or Grey
            p_tom = bk['windows'].get('tomorrow', 0.0) or 0.0
            is_black = bk.get('black_now') or flag == 'black'
            key = 'black:to_red' if is_black else 'black:to_black'
            other = 'black:to_black' if is_black else 'black:to_red'
            sent.discard(other)
            if _r5(p_tom) < RESET:
                sent.discard(key)
            elif _r5(p_tom) >= max(LIKELY, floor) and key not in sent:
                when = _when((bk.get('when') or {}).get('median_time'), now)
                if flag == 'grey':
                    # OURCs has kept the flag Grey at Black-flag levels (Dec 2020, Sep 2024), so say what
                    # the river is doing, not that the flag will change.
                    text = (f'Grey flag: Iffley Lock {_word(p_tom)} back below Black-flag level by the end of tomorrow '
                            f'({_pct(p_tom)}).{_if_so(when, p_tom)}' if is_black
                            else f'Grey flag, but Iffley Lock {_word(p_tom)} at Black-flag level by the end of tomorrow '
                                 f"({_pct(p_tom)}): now {bk.get('level_m', 0):.2f} m. OURCs has kept the flag Grey at this "
                                 f'level before.{_if_so(when, p_tom)}')
                    msgs.append(_msg(river, text, 'grey'))
                else:
                    text = (f'{NAMES[river]} Flag {_word(p_tom)} back to Red from Black by the end of tomorrow ({_pct(p_tom)}).{_if_so(when, p_tom)}' if is_black
                            else f'{NAMES[river]} Flag {_word(p_tom)} to go Black by the end of tomorrow ({_pct(p_tom)}): Iffley Lock is at '
                                 f"{bk.get('level_m', 0):.2f} m.{_if_so(when, p_tom)}")
                    msgs.append(_msg(river, text, 'red' if is_black else 'black', 'down' if is_black else 'up'))
                sent.add(key)
        if est:
            for m in msgs[n_before:]:
                m['body'] += f" (Estimated from {NAMES.get(est.get('from'), est.get('from'))}: {NAMES[river]} gauges offline.)"
        new_state[river] = {'flag': flag, 'sent': sorted(sent), 'up_top': up_top, 'open': open_alerts}
    return msgs, new_state
