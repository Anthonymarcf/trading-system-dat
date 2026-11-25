import json, tempfile, unittest
from datetime import date
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import market_data_pipeline as mp
from data_import import encode_bi5, DataQualityError


def make_fetch(point=1000, price=2000.0, missing=(), fail=(), dup=False, counter=None):
    def fetch(url):
        if counter is not None:
            counter.append(url)
        if any(m in url for m in missing):
            return None
        if any(f in url for f in fail):
            raise ConnectionError(url)
        ticks = [(0, price - .1, price + .1, 1, 1), (1000, price - .1, price + .1, 1, 1), (2000, price, price + .2, 1, 1),
                 (900000, price, price + .2, 1, 1)]  # 15 min silence, then data
        if dup:
            ticks.append(ticks[-1])
        return encode_bi5(ticks, point)
    return fetch


class Pipeline(unittest.TestCase):
    def run_it(self, w, **kw):
        fetch = kw.pop('fetch', make_fetch())
        return mp.run_symbol('XAUUSD', date(2026, 3, 2), date(2026, 3, 4), range(13, 15), Path(w), fetch=fetch, pause=0, workers=2,
                             log=lambda *_: None, **kw)

    def test_downloads_stores_and_reports_without_filling(self):
        with tempfile.TemporaryDirectory() as w:
            r = self.run_it(w)
            self.assertEqual(r['files']['DOWNLOADED'], 6); self.assertTrue(r['complete'])
            self.assertFalse(r['filled_or_invented_data'])
            self.assertTrue(any((Path(w) / f).exists() for f in r['tick_files']))
            self.assertGreater(r['session_silences'], 0)  # the 15-minute silence is documented, not filled
            self.assertTrue((Path(w) / 'XAUUSD_gaps.json').exists())

    def test_resume_uses_cache_and_never_redownloads(self):
        with tempfile.TemporaryDirectory() as w:
            self.run_it(w); calls = []
            r = self.run_it(w, fetch=make_fetch(counter=calls))
            self.assertEqual(calls, []); self.assertEqual(r['files']['CACHED'], 6)

    def test_missing_hours_documented_and_failed_hours_flagged(self):
        with tempfile.TemporaryDirectory() as w:
            r = self.run_it(w, fetch=make_fetch(missing=('/02/02/13h',), fail=('/02/03/14h',)))
            self.assertEqual(r['missing_hours'], 1); self.assertEqual(r['failed_hours'], 1); self.assertFalse(r['complete'])
            g = json.loads((Path(w) / 'XAUUSD_gaps.json').read_text())
            self.assertEqual(g['missing_hours'][0]['reason'], 'NO_FILE_404')
            # a failed hour is retried on the next run, it is not marked as missing
            r2 = self.run_it(w, fetch=make_fetch(missing=('/02/02/13h',)))
            self.assertEqual(r2['files']['DOWNLOADED'], 1); self.assertTrue(r2['complete'])

    def test_circuit_breaker_stops_hammering_a_throttled_feed(self):
        calls = []
        def refuse(url):
            calls.append(url); raise ConnectionError(url)
        with tempfile.TemporaryDirectory() as w:
            r = mp.run_symbol('XAUUSD', date(2026, 3, 2), date(2026, 3, 13), range(13, 21), Path(w), fetch=refuse, pause=0,
                              workers=1, log=lambda *_: None, breaker_limit=5)
            self.assertEqual(len(calls), 5); self.assertEqual(r['failed_hours'], 80); self.assertFalse(r['complete'])

    def test_duplicate_ticks_counted_and_dropped(self):
        with tempfile.TemporaryDirectory() as w:
            r = self.run_it(w, fetch=make_fetch(dup=True))
            self.assertEqual(r['tick_qa']['duplicates_dropped'], 6)

    def test_wrong_divisor_aborts_instead_of_storing_wrong_prices(self):
        with tempfile.TemporaryDirectory() as w:
            with self.assertRaises(DataQualityError):
                self.run_it(w, fetch=make_fetch(price=2.0))

    def test_utc_storage_and_nas100_mapping(self):
        self.assertEqual(mp.INSTRUMENTS['NAS100']['dukascopy'], 'USATECHIDXUSD')
        with tempfile.TemporaryDirectory() as w:
            r = self.run_it(w)
            self.assertIn('UTC', r['timezone'])
            first = (Path(w) / r['bars_file']).read_text().splitlines()[1]
            self.assertTrue(first.split(',')[0].endswith('+00:00'))


if __name__ == '__main__':
    unittest.main()
