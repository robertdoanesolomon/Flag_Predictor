"""
A record of every flag alert sent, for an alert-history page.

Both senders write one KV entry per alert as it goes out, so they never overwrite each other:

* forecast alerts ("likely to change", recalls, Black): push/send_push.py, kind "forecast" (or "test");
* "flag has changed" alerts: the Cloudflare Worker (push/worker/src/index.js), kind "change".

Key ``log:<UTC ISO time>:<river>:<kind>:<n>``. The alert itself (time, river, kind, title, body)
is the key's metadata, so one key listing returns the whole log; the value adds the delivery
counts (sign-ups, sent, failed), which stay out of the public file.

The forecast job (.github/workflows/update_figures.yml) copies the log into
docs/alerts/history.json each run (``python push/alert_log.py sync``), merged by key, so the
history is kept in git even if KV entries are later removed.

    python push/alert_log.py sync     # KV -> docs/alerts/history.json
    python push/alert_log.py show     # print the log, newest first
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / 'docs' / 'alerts' / 'history.json'
PREFIX = 'log:'
FIELDS = ('t', 'river', 'kind', 'title', 'body')
MAX_BODY = 600            # KV metadata is limited to 1024 bytes


def entries(msgs: List[dict], kind: str, now: Optional[datetime] = None) -> List[tuple]:
    """(key, metadata) for each alert of one run; n keeps two alerts in the same second apart."""
    now = now or datetime.now(timezone.utc)
    t = now.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    out = []
    for n, m in enumerate(msgs):
        meta = {'t': t, 'river': m['river'], 'kind': kind, 'title': m['title'], 'body': m['body'][:MAX_BODY]}
        out.append((f"{PREFIX}{t}:{m['river']}:{kind}:{n}", meta))
    return out


def write(cf, msgs: List[dict], kind: str, delivery: Optional[dict] = None, now: Optional[datetime] = None) -> None:
    """Log the alerts of one run. Never raises: a failed log must not stop the alerts."""
    for key, meta in entries(msgs, kind, now):
        try:
            cf.put(key, json.dumps({**meta, **(delivery or {})}), metadata=meta)
        except Exception as exc:  # noqa: BLE001
            print(f'[alerts] could not log {key}: {type(exc).__name__}: {str(exc)[:160]}')


def merge(existing: dict, listed: List[dict]) -> dict:
    """Add the listed KV entries ({name, metadata}) to the history, newest first, one per key."""
    by_id = {a['id']: a for a in existing.get('alerts', [])}
    for k in listed:
        meta = k.get('metadata') or {}
        if not meta.get('t'):
            continue
        by_id[k['name']] = {'id': k['name'], **{f: meta.get(f) for f in FIELDS}}
    alerts = sorted(by_id.values(), key=lambda a: (a['t'], a['id']), reverse=True)
    return {'version': 1, 'alerts': alerts}


def sync(cf, path: Path = HISTORY) -> int:
    """Copy the KV log into the history file; returns the number of alerts in it."""
    existing = json.loads(path.read_text()) if path.exists() else {}
    listed = list(cf.keys_with_metadata(PREFIX))
    hist = {**existing, **merge(existing, listed)}       # keeps any note on the file
    if hist['alerts'] != existing.get('alerts'):
        path.parent.mkdir(parents=True, exist_ok=True)
        hist['updated_at'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        path.write_text(json.dumps(hist, ensure_ascii=False, indent=1) + '\n')
    return len(hist['alerts'])


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cloudflare import Cloudflare
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['sync', 'show'])
    args = ap.parse_args()
    cf = Cloudflare()
    if not cf.configured or not cf.find_namespace():
        print('[alert log] Cloudflare not configured; nothing to do')
        return
    if args.action == 'sync':
        print(f'[alert log] {sync(cf)} alerts in {HISTORY.relative_to(ROOT)}')
    else:
        for a in merge({}, list(cf.keys_with_metadata(PREFIX)))['alerts']:
            print(f"{a['t']}  {a['kind']:8} {a['title']}: {a['body']}")


if __name__ == '__main__':
    main()
