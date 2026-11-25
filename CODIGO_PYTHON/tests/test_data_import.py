"""Importer tests with bid/ask use cases. Synthetic fixtures only (no market claims)."""
import importlib.util, sys, tempfile, unittest
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/f'{name}.py')
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
di=load('data_import'); rb=load('run_backtest')
H=datetime(2026,1,5,14,tzinfo=timezone.utc)

class TestBi5(unittest.TestCase):
    def test_roundtrip_prices_and_timestamps(self):
        raw=di.encode_bi5([(0,4000.10,4000.40,1.,2.),(1500,4000.20,4000.50,1.,1.),(299_999,4001.0,4001.3,1.,1.)],1000)
        t=di.decode_bi5(raw,H,1000)
        self.assertEqual(len(t),3)
        self.assertAlmostEqual(t.bid[0],4000.10);self.assertAlmostEqual(t.ask[0],4000.40)
        self.assertEqual(t.timestamp[1],pd.Timestamp('2026-01-05T14:00:01.500Z'))

    def test_empty_file_means_no_ticks(self):
        self.assertTrue(di.decode_bi5(b'',H,1000).empty)

    def test_corrupt_and_truncated_payloads_raise(self):
        with self.assertRaises(di.DataQualityError):di.decode_bi5(b'not-lzma',H,1000)
        import lzma
        with self.assertRaises(di.DataQualityError):di.decode_bi5(lzma.compress(b'x'*19,format=lzma.FORMAT_ALONE),H,1000)

    def test_naive_hour_rejected(self):
        with self.assertRaises(di.DataQualityError):di.decode_bi5(b'',datetime(2026,1,5,14),1000)

    def test_offset_beyond_hour_rejected(self):
        raw=di.encode_bi5([(3_600_000,1.,1.1,1.,1.)],1000)
        with self.assertRaises(di.DataQualityError):di.decode_bi5(raw,H,1000)

class TestTicksAndBars(unittest.TestCase):
    def ticks(self,rows):
        return pd.DataFrame(rows,columns=['timestamp','bid','ask']).assign(
            timestamp=lambda d:pd.to_datetime(d.timestamp,utc=True))

    def test_crossed_and_nonpositive_quotes_dropped_not_repaired(self):
        t=self.ticks([('2026-01-05T14:30:00Z',100,100.2),('2026-01-05T14:30:01Z',100.3,100.1),
                      ('2026-01-05T14:30:02Z',0,100.2),('2026-01-05T14:30:03Z',100,100)])
        c,qa=di.clean_ticks(t)
        self.assertEqual(qa['crossed_dropped'],1);self.assertEqual(qa['nonpositive_dropped'],1)
        self.assertEqual(len(c),2)  # locked quote (bid==ask) kept

    def test_bars_use_mid_and_first_spread_and_bar_start(self):
        t=self.ticks([('2026-01-05T14:30:10Z',100.0,100.4),('2026-01-05T14:33:00Z',101.0,101.2),
                      ('2026-01-05T14:34:59Z',99.0,99.6),('2026-01-05T14:35:00Z',99.5,99.7)])
        b=di.ticks_to_bars(di.clean_ticks(t)[0],5)
        self.assertEqual(len(b),2)
        self.assertEqual(b.timestamp[0],pd.Timestamp('2026-01-05T14:30Z'))
        self.assertAlmostEqual(b.open[0],100.2);self.assertAlmostEqual(b.high[0],101.1)
        self.assertAlmostEqual(b.low[0],99.3);self.assertAlmostEqual(b.close[0],99.3)
        self.assertAlmostEqual(b.spread[0],0.4);self.assertAlmostEqual(b.spread_max[0],0.6)
        self.assertAlmostEqual(b.bid_close[0],99.0);self.assertAlmostEqual(b.ask_close[0],99.6)
        self.assertEqual(b.ticks[0],3)

    def test_no_forward_fill_of_empty_bars(self):
        t=self.ticks([('2026-01-05T14:30:00Z',100,100.2),('2026-01-05T14:45:00Z',100,100.2)])
        self.assertEqual(len(di.ticks_to_bars(t,5)),2)

    def test_sanity_range_catches_wrong_divisor(self):
        t=self.ticks([('2026-01-05T14:30:00Z',4.0001,4.0004)])
        with self.assertRaises(di.DataQualityError):di.clean_ticks(t,di.SANITY_RANGE['XAUUSD'])

    def test_dst_bars_map_to_ny_session(self):
        # 09:30 NY = 14:30Z in January (EST) and 13:30Z in July (EDT)
        t=self.ticks([('2026-01-05T14:30:00Z',100,100.2),('2026-07-06T13:30:00Z',100,100.2)])
        loc=di.ticks_to_bars(t).timestamp.dt.tz_convert('America/New_York').dt.strftime('%H:%M')
        self.assertEqual(list(loc),['09:30','09:30'])

    def test_bidask_csv_requires_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'t.csv';p.write_text('timestamp,bid,ask\n2026-01-05 14:30:00,100,100.2\n')
            with self.assertRaises(di.DataQualityError):di.bidask_csv_to_bars(p)

    def test_end_to_end_bidask_csv_feeds_engine_with_spread(self):
        rows=['timestamp,bid,ask']
        for k in range(78):
            ts=pd.Timestamp('2026-01-05T14:30Z')+pd.Timedelta(minutes=5*k)
            rows.append(f'{ts.isoformat()},{100+k*.01:.2f},{100.3+k*.01:.2f}')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'t.csv';p.write_text('\n'.join(rows)+'\n')
            bars,qa=di.bidask_csv_to_bars(p)
            out=Path(tmp)/'bars.csv';di.write_bars(bars,out)
            cfg=rb.Config(symbol='SYN',venue='SYN',point_value=1,tick_size=.01)
            df=rb.read_bars(out,cfg)
            self.assertIn('spread',df.columns);self.assertAlmostEqual(df.spread.iloc[0],0.3)
            f=rb.compute_features(df,cfg)
            self.assertTrue(f.valid_session.all())
            self.assertEqual(di.qa_report(bars)['complete_sessions'],1)

    def test_yahoo_import_has_no_spread(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'y.csv'
            p.write_text('Datetime,Open,High,Low,Close,Volume\n2026-11-02 09:30:00-05:00,1,2,0.5,1.5,10\n')
            b=di.yahoo_csv_to_bars(p)
            self.assertNotIn('spread',b.columns);self.assertEqual(str(b.timestamp[0]),'2026-11-02 14:30:00+00:00')

if __name__=='__main__':unittest.main()
