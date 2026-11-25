#!/usr/bin/env python3
"""Market-data importers for the research engine. OFFLINE / RESEARCH ONLY. No broker, no orders.

Produces the canonical bar CSV consumed by run_backtest.read_bars:
    timestamp (bar START, ISO-8601 with +00:00), open, high, low, close (MID prices), volume,
    spread (ask-bid at the first quote of the bar, price points), plus QA columns
    bid_close, ask_close, spread_mean, spread_max, ticks, crossed_dropped.

Sources
- Dukascopy tick files (*.bi5, LZMA, 20-byte big-endian records: ms, ask, bid, ask_vol, bid_vol).
  Free historical feed; terms of use must be accepted by the user. Quotes are Dukascopy's
  own liquidity, NOT the user's broker (XTB). Volume is a tick-count proxy, not exchange volume.
- Generic bid/ask tick CSV (timestamp,bid,ask[,bid_volume,ask_volume]).
- Yahoo/yfinance OHLCV CSV (no bid/ask -> no spread column; engine falls back to config spread).

The downloader only issues HTTP GETs to the public datafeed and caches raw files with SHA256.
It must run on a machine whose network allows datafeed.dukascopy.com (not the cloud sandbox).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import lzma
import struct
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RECORD = struct.Struct('>IIIff')
# Price divisor per instrument. VERIFY with sanity_range before trusting a new symbol.
DUKASCOPY_POINT = {'XAUUSD': 1000, 'XAGUSD': 1000, 'EURUSD': 100000, 'USDJPY': 1000}
SANITY_RANGE = {'XAUUSD': (300.0, 20000.0), 'XAGUSD': (3.0, 500.0)}
DUKASCOPY_URL = 'https://datafeed.dukascopy.com/datafeed/{sym}/{y:04d}/{m0:02d}/{d:02d}/{h:02d}h_ticks.bi5'


class DataQualityError(ValueError):
    pass


# ---------------------------------------------------------------- Dukascopy decoding
def decode_bi5(raw: bytes, hour_start_utc: datetime, point: int) -> pd.DataFrame:
    """Decode one hourly bi5 file. Empty payload (market closed) -> empty frame."""
    if hour_start_utc.tzinfo is None:
        raise DataQualityError('hour_start_utc must be timezone-aware UTC')
    cols = ['timestamp', 'bid', 'ask', 'bid_volume', 'ask_volume']
    if not raw:
        return pd.DataFrame(columns=cols)
    try:
        data = lzma.decompress(raw)
    except lzma.LZMAError as e:
        raise DataQualityError(f'Corrupt bi5 payload for {hour_start_utc.isoformat()}: {e}') from e
    if len(data) % RECORD.size:
        raise DataQualityError(f'Truncated bi5 payload ({len(data)} bytes) for {hour_start_utc.isoformat()}')
    arr = np.frombuffer(data, dtype=np.dtype([('ms', '>u4'), ('ask', '>u4'), ('bid', '>u4'),
                                              ('askv', '>f4'), ('bidv', '>f4')]))
    if len(arr) and (np.diff(arr['ms'].astype(np.int64)) < 0).any():
        raise DataQualityError('Tick offsets not monotonic')
    if len(arr) and arr['ms'].max() >= 3_600_000:
        raise DataQualityError('Tick offset beyond the hour')
    ts = pd.Timestamp(hour_start_utc).tz_convert('UTC') + pd.to_timedelta(arr['ms'].astype(np.int64), unit='ms')
    return pd.DataFrame({'timestamp': ts, 'bid': arr['bid'] / point, 'ask': arr['ask'] / point,
                         'bid_volume': arr['bidv'].astype(float), 'ask_volume': arr['askv'].astype(float)})


def encode_bi5(ticks: list[tuple[int, float, float, float, float]], point: int) -> bytes:
    """Inverse of decode_bi5 (ms, bid, ask, bid_vol, ask_vol). Used to build test fixtures."""
    payload = b''.join(RECORD.pack(ms, round(ask * point), round(bid * point), av, bv)
                       for ms, bid, ask, bv, av in ticks)
    return lzma.compress(payload, format=lzma.FORMAT_ALONE) if payload else b''


# ---------------------------------------------------------------- tick validation & bars
def clean_ticks(ticks: pd.DataFrame, sanity: tuple[float, float] | None = None) -> tuple[pd.DataFrame, dict]:
    """Validate bid/ask ticks. Crossed (ask<bid) and non-positive quotes are DROPPED and counted,
    never repaired. Locked (ask==bid) quotes are kept. Duplicated identical rows dropped."""
    t = ticks.copy()
    if t.empty:
        return t, {'ticks_in': 0, 'ticks_out': 0, 'crossed_dropped': 0, 'nonpositive_dropped': 0,
                   'duplicates_dropped': 0}
    if t['timestamp'].dt.tz is None:
        raise DataQualityError('Tick timestamps must be timezone-aware')
    for c in ('bid', 'ask'):
        t[c] = pd.to_numeric(t[c], errors='raise')
    n0 = len(t)
    finite = np.isfinite(t['bid']) & np.isfinite(t['ask'])
    nonpos = ~finite | (t['bid'] <= 0) | (t['ask'] <= 0)
    crossed = ~nonpos & (t['ask'] < t['bid'])
    t = t[~nonpos & ~crossed]
    dups = t.duplicated()
    t = t[~dups].sort_values('timestamp', kind='stable')
    if sanity and len(t):
        med = float(((t['bid'] + t['ask']) / 2).median())
        if not sanity[0] <= med <= sanity[1]:
            raise DataQualityError(f'Median price {med} outside sanity range {sanity}: wrong point divisor?')
    return t.reset_index(drop=True), {'ticks_in': n0, 'ticks_out': len(t), 'crossed_dropped': int(crossed.sum()),
                                      'nonpositive_dropped': int(nonpos.sum()), 'duplicates_dropped': int(dups.sum())}


def ticks_to_bars(ticks: pd.DataFrame, minutes: int = 5) -> pd.DataFrame:
    """Aggregate CLEAN bid/ask ticks to bars stamped at bar START (UTC). Empty bars are not created
    (no forward fill); the engine rejects sessions with missing bars."""
    cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'spread', 'bid_close', 'ask_close',
            'spread_mean', 'spread_max', 'ticks']
    if ticks.empty:
        return pd.DataFrame(columns=cols)
    t = ticks.copy()
    t['mid'] = (t['bid'] + t['ask']) / 2
    t['spr'] = t['ask'] - t['bid']
    t['bar'] = t['timestamp'].dt.floor(f'{minutes}min')
    g = t.groupby('bar', sort=True)
    bars = pd.DataFrame({
        'open': g['mid'].first(), 'high': g['mid'].max(), 'low': g['mid'].min(), 'close': g['mid'].last(),
        'volume': g['mid'].size().astype(float),  # tick count proxy
        'spread': g['spr'].first(), 'bid_close': g['bid'].last(), 'ask_close': g['ask'].last(),
        'spread_mean': g['spr'].mean(), 'spread_max': g['spr'].max(), 'ticks': g['mid'].size(),
    }).reset_index().rename(columns={'bar': 'timestamp'})
    bars['timestamp'] = bars['timestamp'].dt.tz_convert('UTC')
    return bars[cols]


def bidask_csv_to_bars(path: Path, minutes: int = 5, sanity=None) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    need = {'timestamp', 'bid', 'ask'}
    if not need.issubset(df.columns):
        raise DataQualityError('bid/ask CSV requires timestamp,bid,ask')
    s = df['timestamp'].astype(str).str.strip()
    if not s.str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$', regex=True).all():
        raise DataQualityError('All timestamps must end with an explicit UTC offset or Z')
    df['timestamp'] = pd.to_datetime(s, utc=True, format='ISO8601')
    clean, qa = clean_ticks(df, sanity)
    return ticks_to_bars(clean, minutes), qa


def yahoo_csv_to_bars(path: Path) -> pd.DataFrame:
    """yfinance .history() CSV (Datetime/Date,Open,High,Low,Close,Volume). No bid/ask available."""
    df = pd.read_csv(path)
    tcol = 'Datetime' if 'Datetime' in df.columns else 'Date'
    out = pd.DataFrame({'timestamp': pd.to_datetime(df[tcol], utc=True),
                        'open': df['Open'], 'high': df['High'], 'low': df['Low'], 'close': df['Close'],
                        'volume': df['Volume']})
    return out.sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)


def write_bars(bars: pd.DataFrame, path: Path) -> str:
    out = bars.copy()
    out['timestamp'] = out['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S+00:00')
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format='%.6f')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qa_report(bars: pd.DataFrame, tz: str = 'America/New_York', session=('09:30', '16:00'), minutes=5) -> dict:
    if bars.empty:
        return {'bars': 0}
    loc = bars['timestamp'].dt.tz_convert(tz)
    clock = loc.dt.strftime('%H:%M'); day = loc.dt.strftime('%Y-%m-%d')
    in_s = (clock >= session[0]) & (clock < session[1])
    expected = int((datetime.strptime(session[1], '%H:%M') - datetime.strptime(session[0], '%H:%M')).seconds // 60 // minutes)
    per_day = in_s.groupby(day).sum()
    rep = {'bars': int(len(bars)), 'first': bars['timestamp'].min().isoformat(), 'last': bars['timestamp'].max().isoformat(),
           'days_with_data': int(len(per_day)), 'complete_sessions': int((per_day == expected).sum()),
           'incomplete_sessions': int(((per_day > 0) & (per_day < expected)).sum()),
           'duplicate_timestamps': int(bars['timestamp'].duplicated().sum())}
    if 'spread' in bars:
        s = bars.loc[in_s, 'spread']
        rep.update({'spread_session_median': float(s.median()), 'spread_session_p95': float(s.quantile(.95)),
                    'spread_session_max': float(s.max())})
    return rep


# ---------------------------------------------------------------- downloader (run on user PC)
def _fetch(url: str, retries: int = 4, timeout: int = 30) -> bytes | None:
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'research-backtest/1.0'})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None  # no file for that hour (weekend / holiday / not yet published)
            time.sleep(2 ** k)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 ** k)
    raise ConnectionError(f'Failed after {retries} retries: {url}')


def download_dukascopy(symbol: str, start: date, end: date, hours_utc: range, cache: Path,
                       pause: float = 0.15, log=print) -> pd.DataFrame:
    """Download hourly tick files [start, end] for the given UTC hours, weekdays only. Caches raw bi5."""
    point = DUKASCOPY_POINT[symbol]
    frames = []; manifest = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            for h in hours_utc:
                f = cache / symbol / f'{d:%Y}' / f'{d:%m}' / f'{d:%d}' / f'{h:02d}h_ticks.bi5'
                if f.exists():
                    raw = f.read_bytes()
                else:
                    raw = _fetch(DUKASCOPY_URL.format(sym=symbol, y=d.year, m0=d.month - 1, d=d.day, h=h))
                    if raw is None:
                        continue
                    f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(raw)
                    time.sleep(pause)
                hs = datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc)
                frames.append(decode_bi5(raw, hs, point))
                manifest.append({'file': str(f.relative_to(cache)), 'sha256': hashlib.sha256(raw).hexdigest(),
                                 'bytes': len(raw)})
            log(f'{d} ok')
        d += timedelta(days=1)
    (cache / f'{symbol}_manifest.json').write_text(json.dumps(manifest, indent=1))
    frames = [x for x in frames if len(x)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['timestamp', 'bid', 'ask'])


def main(argv=None):
    ap = argparse.ArgumentParser(description='Research data importers (no broker).')
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dukascopy'); d.add_argument('--symbol', default='XAUUSD')
    d.add_argument('--start', required=True); d.add_argument('--end', required=True)
    d.add_argument('--hours-utc', default='13-20', help='inclusive UTC hour range; 13-20 covers 09:30-16:00 NY all year')
    d.add_argument('--cache', type=Path, required=True); d.add_argument('--out', type=Path, required=True)
    d.add_argument('--minutes', type=int, default=5)
    c = sub.add_parser('bidask-csv'); c.add_argument('--input', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True); c.add_argument('--minutes', type=int, default=5)
    y = sub.add_parser('yahoo'); y.add_argument('--input', type=Path, required=True); y.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'dukascopy':
        h0, h1 = map(int, a.hours_utc.split('-'))
        ticks = download_dukascopy(a.symbol, date.fromisoformat(a.start), date.fromisoformat(a.end), range(h0, h1 + 1), a.cache)
        clean, tqa = clean_ticks(ticks, SANITY_RANGE.get(a.symbol))
        bars = ticks_to_bars(clean, a.minutes)
    elif a.cmd == 'bidask-csv':
        bars, tqa = bidask_csv_to_bars(a.input, a.minutes)
    else:
        bars, tqa = yahoo_csv_to_bars(a.input), {'bid_ask': False}
    digest = write_bars(bars, a.out)
    rep = {'source': a.cmd, 'output': str(a.out), 'sha256': digest, 'tick_qa': tqa, 'bar_qa': qa_report(bars)}
    a.out.with_suffix('.qa.json').write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, default=str))


if __name__ == '__main__':
    sys.exit(main())
