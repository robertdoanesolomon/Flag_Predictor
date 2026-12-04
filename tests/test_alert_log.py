"""Checks for the alert log (push/alert_log.py)."""

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'push'))

import alert_log  # noqa: E402

NOW = datetime(2026, 12, 4, 16, 5, 7, 123000, tzinfo=timezone.utc)
MSGS = [{'river': 'isis', 'title': 'Isis Flag', 'body': '⬆️ 🟠 Likely up to Amber by the end of tomorrow (70%).'},
        {'river': 'godstow', 'title': 'Godstow Flag', 'body': 'x' * 900}]


class FakeKV:
    def __init__(self):
        self.store = {}

    def put(self, key, value, metadata=None):
        if 'fail' in value:
            raise RuntimeError('boom')
        self.store[key] = (value, metadata)

    def keys_with_metadata(self, prefix):
        for k, (_, meta) in sorted(self.store.items()):
            if k.startswith(prefix):
                yield {'name': k, 'metadata': meta}


class AlertLogTests(unittest.TestCase):
    def test_entries_keys_and_metadata(self):
        e = alert_log.entries(MSGS, 'forecast', NOW)
        self.assertEqual(e[0][0], 'log:2026-12-04T16:05:07Z:isis:forecast:0')
        self.assertEqual(e[1][0], 'log:2026-12-04T16:05:07Z:godstow:forecast:1')
        self.assertEqual(len(e[1][1]['body']), alert_log.MAX_BODY)
        self.assertLess(len(json.dumps(e[1][1]).encode()), 1024)

    def test_write_keeps_counts_out_of_metadata_and_never_raises(self):
        kv = FakeKV()
        alert_log.write(kv, MSGS[:1], 'forecast', {'signups': {'isis': 3}, 'sent': 3}, NOW)
        value, meta = kv.store['log:2026-12-04T16:05:07Z:isis:forecast:0']
        self.assertEqual(json.loads(value)['sent'], 3)
        self.assertNotIn('sent', meta)
        alert_log.write(kv, [{'river': 'isis', 'title': 'Isis Flag', 'body': 'fail'}], 'forecast', None, NOW)  # no raise

    def test_sync_merges_newest_first_and_keeps_old(self):
        kv = FakeKV()
        alert_log.write(kv, MSGS[:1], 'forecast', None, NOW)
        kv.store['log:2026-12-04T17:00:00Z:isis:change:0'] = ('{}', {'t': '2026-12-04T17:00:00Z', 'river': 'isis',
                                                                      'kind': 'change', 'title': 'Isis Flag', 'body': 'Now Amber.'})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'alerts' / 'history.json'
            path.parent.mkdir()
            path.write_text(json.dumps({'alerts': [{'id': 'log:old', 't': '2026-11-01T00:00:00Z', 'river': 'godstow',
                                                    'kind': 'forecast', 'title': 'Godstow Flag', 'body': 'old'}]}))
            self.assertEqual(alert_log.sync(kv, path), 3)
            hist = json.loads(path.read_text())
            self.assertEqual([a['kind'] for a in hist['alerts']], ['change', 'forecast', 'forecast'])
            self.assertEqual(hist['alerts'][-1]['body'], 'old')
            before = path.read_text()
            alert_log.sync(kv, path)                     # nothing new: file untouched
            self.assertEqual(path.read_text(), before)


if __name__ == '__main__':
    unittest.main()
