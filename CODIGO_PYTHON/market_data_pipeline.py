#!/usr/bin/env python3
"""Automated, resumable Dukascopy tick downloader + quality control. RESEARCH ONLY, no broker.

Run on the owner's PC (the cloud sandbox is blocked by datafeed.dukascopy.com):

  python market_data_pipeline.py --symbols XAUUSD NAS100 --years 2 --end 2026-11-13 --work ..\\datos_reales

What it does
- Downloads hourly bid/ask tick files (bi5) for the UTC hours that cover the NY cash session, weekdays only.
  Raw files are cached byte-for-byte with SHA256, written atomically, and never re-downloaded (resumable).
- Normalizes everything to UTC. The engine converts to America/New_York itself, so DST is handled in one place.
- Per month, drops crossed/non-positive quotes and exact duplicate rows (all counted, never repaired) and stores
  the ticks compressed (Parquet if pyarrow is installed, else gzip CSV).
- Documents every gap and never fills it: hours with no file, hours that failed to download, and silences
  inside the session longer than --gap-seconds. Missing bars stay missing; the engine rejects incomplete sessions.
- Writes bars (5m, mid price, observed spread) and DATA_QUALITY_REPORT.json / .md with the SHA256 of each output.

Symbols: XAUUSD -> Dukascopy XAUUSD; NAS100 -> Dukascopy USATECHIDXUSD (Nasdaq-100 index CFD feed).
The price divisor of NAS100 is NOT verified from this sandbox: a sanity range aborts the instrument with a clear
error if the median price looks wrong, instead of storing wrong prices. Volume is a tick-count proxy.
Dukascopy quotes are not your broker's quotes; use them for research, not for fills.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from data_import import (DataQualityError, _fetch, clean_ticks, decode_bi5, qa_report, ticks_to_bars, write_bars)

INSTRUMENTS = {
    'XAUUSD': {'dukascopy': 'XAUUSD', 'point': 1000, 'sanity': (300.0, 20000.0)},
    'NAS100': {'dukascopy': 'USATECHIDXUSD', 'point': 1000, 'sanity': (3000.0, 60000.0)},
}
URL = 'https://datafeed.dukascopy.com/datafeed/{sym}/{y:04d}/{m0:02d}/{d:02d}/{h:02d}h_ticks.bi5'


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def expected_hours(start: date, end: date, hours: range):
    d = start
    while d <= end:
        if d.weekday() < 5:
            for h in hours:
                yield d, h
        d += timedelta(days=1)


class CircuitBreaker:
    """Stops new requests after `limit` consecutive connection failures, so a throttled feed is not hammered.
    Hours not attempted are reported as FAILED and resumed on the next run."""
    def __init__(self, limit: int = 20):
        self.limit = limit; self.consecutive = 0

    @property
    def open(self) -> bool:
        return self.consecutive >= self.limit


def fetch_hour(duk: str, d: date, h: int, cache: Path, fetch=_fetch, pause: float = 0.1,
               breaker: 'CircuitBreaker | None' = None) -> tuple[str, bytes | None]:
    """Returns (status, raw). status: CACHED | DOWNLOADED | NO_FILE | FAILED. A cached empty file means the
    feed published an empty hour; a '.404' marker means there is no file for that hour."""
    f = cache / duk / f'{d:%Y}' / f'{d:%m}' / f'{d:%d}' / f'{h:02d}h_ticks.bi5'
    marker = f.with_suffix('.404')
    if f.exists():
        return 'CACHED', f.read_bytes()
    if marker.exists():
        return 'NO_FILE', None
    if breaker is not None and breaker.open:
        return 'FAILED', None
    try:
        raw = fetch(URL.format(sym=duk, y=d.year, m0=d.month - 1, d=d.day, h=h))
    except ConnectionError:
        if breaker is not None:
            breaker.consecutive += 1
        return 'FAILED', None  # retried on the next run; never replaced by invented data
    if breaker is not None:
        breaker.consecutive = 0
    time.sleep(pause)
    if raw is None:
        _atomic_write(marker, b'')
        return 'NO_FILE', None
    _atomic_write(f, raw)
    return 'DOWNLOADED', raw


def session_gaps(ticks: pd.DataFrame, gap_seconds: float, session_hours_utc: range) -> list[dict]:
    """Silences longer than gap_seconds between consecutive ticks inside the same UTC day and session hours.
    Documented only. Nothing is filled."""
    if len(ticks) < 2:
        return []
    t = ticks['timestamp']
    dt = t.diff().dt.total_seconds()
    mask = (dt > gap_seconds) & t.dt.hour.isin(list(session_hours_utc)) & (t.dt.date == t.shift().dt.date)
    out = []
    for i in dt[mask].index:
        out.append({'from_utc': t[i - 1].isoformat(), 'to_utc': t[i].isoformat(), 'seconds': float(dt[i])})
    return out


def store_ticks(ticks: pd.DataFrame, path_noext: Path) -> Path:
    path_noext.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow  # noqa: F401
        p = path_noext.with_suffix('.parquet')
        ticks.to_parquet(p, index=False, compression='zstd')
    except ImportError:
        p = path_noext.with_suffix('.csv.gz')
        out = ticks.copy()
        out['timestamp'] = out['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S.%f+00:00')
        out.to_csv(p, index=False, compression='gzip', float_format='%.5f')
    return p


def run_symbol(sym: str, start: date, end: date, hours: range, work: Path, gap_seconds: float = 300.0,
               workers: int = 2, minutes: int = 5, fetch=_fetch, pause: float = 0.5, log=print,
               breaker_limit: int = 20) -> dict:
    spec = INSTRUMENTS[sym]
    duk, point = spec['dukascopy'], spec['point']
    cache = work / 'raw_bi5'
    jobs = list(expected_hours(start, end, hours))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        breaker = CircuitBreaker(breaker_limit)
        results = list(ex.map(lambda j: (j, *fetch_hour(duk, j[0], j[1], cache, fetch, pause, breaker)), jobs))
    if breaker.open:
        log(f'{sym}: feed refused {breaker_limit} requests in a row; stopped early. Re-run later to resume.')
    status = {'CACHED': 0, 'DOWNLOADED': 0, 'NO_FILE': 0, 'FAILED': 0}
    missing, failed, frames_by_month, raw_manifest = [], [], {}, []
    for (d, h), st, raw in results:
        status[st] += 1
        stamp = datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc).isoformat()
        if st == 'NO_FILE':
            missing.append({'hour_utc': stamp, 'reason': 'NO_FILE_404'})
            continue
        if st == 'FAILED':
            failed.append({'hour_utc': stamp, 'reason': 'DOWNLOAD_FAILED_RETRY_NEXT_RUN'})
            continue
        raw_manifest.append({'hour_utc': stamp, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
        frame = decode_bi5(raw, datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc), point)
        if len(frame):
            frames_by_month.setdefault(f'{d:%Y-%m}', []).append(frame)
        else:
            missing.append({'hour_utc': stamp, 'reason': 'EMPTY_HOUR_PUBLISHED'})
    tick_qa = {'ticks_in': 0, 'ticks_out': 0, 'crossed_dropped': 0, 'nonpositive_dropped': 0, 'duplicates_dropped': 0}
    stored, gaps, clean_months = [], [], []
    for month, frames in sorted(frames_by_month.items()):
        clean, qa = clean_ticks(pd.concat(frames, ignore_index=True), spec['sanity'])  # raises on wrong divisor
        for k in tick_qa:
            tick_qa[k] += qa[k]
        gaps += session_gaps(clean, gap_seconds, hours)
        stored.append(str(store_ticks(clean, work / 'ticks' / sym / f'ticks_{month}').relative_to(work)))
        clean_months.append(clean)
        log(f'{sym} {month}: {qa["ticks_out"]} ticks')
    all_ticks = pd.concat(clean_months, ignore_index=True) if clean_months else pd.DataFrame(
        columns=['timestamp', 'bid', 'ask', 'bid_volume', 'ask_volume'])
    if len(all_ticks):  # duplicates that straddle two hour files
        before = len(all_ticks)
        all_ticks = all_ticks.drop_duplicates().sort_values('timestamp', kind='stable').reset_index(drop=True)
        tick_qa['duplicates_dropped'] += before - len(all_ticks)
        tick_qa['ticks_out'] = len(all_ticks)
    bars = ticks_to_bars(all_ticks, minutes)
    bars_path = work / f'{sym}_{minutes}m_bidask_dukascopy.csv'
    if bars.empty:  # nothing downloaded yet: header only, the research steps will report NO_DATA
        bars_path.write_text(','.join(bars.columns) + '\n')
        digest = hashlib.sha256(bars_path.read_bytes()).hexdigest()
    else:
        digest = write_bars(bars, bars_path)
    (work / f'{sym}_gaps.json').write_text(json.dumps({'missing_hours': missing, 'failed_hours': failed,
                                                       'session_silences': gaps}, indent=1))
    (work / f'{sym}_raw_manifest.json').write_text(json.dumps(raw_manifest, indent=1))
    return {'symbol': sym, 'dukascopy_symbol': duk, 'period': [start.isoformat(), end.isoformat()],
            'hours_utc': [hours.start, hours.stop - 1], 'files': status, 'tick_qa': tick_qa,
            'missing_hours': len(missing), 'failed_hours': len(failed), 'session_silences_over_s': gap_seconds,
            'session_silences': len(gaps), 'tick_files': stored, 'bars_file': bars_path.name, 'bars_sha256': digest,
            'bar_qa': qa_report(bars, minutes=minutes), 'timezone': 'UTC storage; session logic in America/New_York',
            'filled_or_invented_data': False,
            'complete': status['FAILED'] == 0}


def main(argv=None):
    ap = argparse.ArgumentParser(description='Dukascopy tick downloader with quality control (no broker).')
    ap.add_argument('--symbols', nargs='+', default=['XAUUSD', 'NAS100'], choices=sorted(INSTRUMENTS))
    ap.add_argument('--years', type=float, default=2.0)
    ap.add_argument('--start'); ap.add_argument('--end', default=None, help='default: yesterday (UTC)')
    ap.add_argument('--hours-utc', default='13-20'); ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--gap-seconds', type=float, default=300.0); ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--pause', type=float, default=0.5, help='seconds between requests per worker')
    ap.add_argument('--minutes', type=int, default=5)
    a = ap.parse_args(argv)
    end = date.fromisoformat(a.end) if a.end else datetime.now(timezone.utc).date() - timedelta(days=1)
    start = date.fromisoformat(a.start) if a.start else end - timedelta(days=round(365.25 * a.years))
    h0, h1 = map(int, a.hours_utc.split('-'))
    a.work.mkdir(parents=True, exist_ok=True)
    reports = []
    for s in a.symbols:
        try:
            reports.append(run_symbol(s, start, end, range(h0, h1 + 1), a.work, a.gap_seconds, a.workers, a.minutes,
                                      pause=a.pause))
        except DataQualityError as e:
            reports.append({'symbol': s, 'error': str(e), 'complete': False})
    (a.work / 'DATA_QUALITY_REPORT.json').write_text(json.dumps(reports, indent=2, default=str))
    lines = ['# Data quality report', '', 'Nothing was interpolated, forward-filled or invented.', '']
    for r in reports:
        if 'error' in r:
            lines += [f"## {r['symbol']}: ABORTED", r['error'], '']
            continue
        lines += [f"## {r['symbol']} ({r['period'][0]} to {r['period'][1]})",
                  f"- files: {r['files']}", f"- ticks kept: {r['tick_qa']['ticks_out']} (crossed dropped {r['tick_qa']['crossed_dropped']}, "
                  f"duplicates dropped {r['tick_qa']['duplicates_dropped']})",
                  f"- hours without data: {r['missing_hours']}; failed downloads: {r['failed_hours']}; "
                  f"silences > {r['session_silences_over_s']}s: {r['session_silences']}",
                  f"- complete NY sessions: {r['bar_qa'].get('complete_sessions')} of {r['bar_qa'].get('days_with_data')} days with data",
                  f"- bars: {r['bars_file']} sha256 {r['bars_sha256']}", '']
    (a.work / 'DATA_QUALITY_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps([{k: r.get(k) for k in ('symbol', 'complete', 'error', 'files', 'missing_hours', 'session_silences')} for r in reports], default=str))
    return 0 if all(r.get('complete') for r in reports) else 2


if __name__ == '__main__':
    sys.exit(main())
