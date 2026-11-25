#!/usr/bin/env python3
"""Rolling walk-forward for the bar engine. RESEARCH ONLY, no broker.

For each fold: choose parameters on TRAIN dates only, then run them unchanged on the following
TEST dates. The frozen baseline config is also run on every TEST window as the honest benchmark.

Leakage controls
- selection only ever receives the train slice (asserted: max train date < min test date);
- an embargo of N calendar days between train and test (default 1);
- features (ORB, VWAP, FVG) are rebuilt per session and positions close intraday, so no state
  crosses the train/test boundary;
- min_net_rr is never lowered below the policy value (1.5) by the grid;
- each fold starts at initial_equity (5,000) so the $70 budget base is unchanged; OOS P&L is
  summed, not compounded.
"""
from __future__ import annotations
import argparse
import itertools
import json
import traceback
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pandas as pd

from run_backtest import Config, backtest, read_bars

DEFAULT_GRID = {'fvg_age_bars': [6, 12, 24], 'max_hold_bars': [12, 18, 36]}
POLICY_MIN_RR = 1.5


def make_folds(dates: list[str], train_months: int, test_months: int, embargo_days: int = 1) -> list[dict]:
    d = pd.to_datetime(pd.Series(sorted(set(dates))))
    if d.empty:
        return []
    folds = []
    start = d.min().normalize()
    while True:
        tr_end = start + pd.DateOffset(months=train_months) - pd.Timedelta(days=1)
        te_start = tr_end + pd.Timedelta(days=1 + embargo_days)
        te_end = tr_end + pd.DateOffset(months=test_months)
        if te_start > d.max():
            break
        folds.append({'train_start': start.strftime('%Y-%m-%d'), 'train_end': tr_end.strftime('%Y-%m-%d'),
                      'test_start': te_start.strftime('%Y-%m-%d'), 'test_end': te_end.strftime('%Y-%m-%d')})
        start = start + pd.DateOffset(months=test_months)
    return folds


def _slice(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    return df.loc[(df['date'] >= a) & (df['date'] <= b)].reset_index(drop=True)


def grid_configs(base: Config, grid: dict) -> list[Config]:
    keys = sorted(grid)
    out = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        c = replace(base, **dict(zip(keys, vals)))
        if c.min_net_rr < POLICY_MIN_RR:
            raise ValueError('Grid may not lower min_net_rr below policy 1.5')
        out.append(c)
    return out


def select_on_train(train: pd.DataFrame, base: Config, grid: dict, min_trades: int) -> tuple[Config, list]:
    """Pick by train expectancy_R; if no candidate has >= min_trades, keep the frozen baseline."""
    scores = []
    for c in grid_configs(base, grid):
        m = backtest(train, c)['metrics']
        scores.append({'params': {k: getattr(c, k) for k in grid}, 'trades': m['trades'],
                       'expectancy_R': m['expectancy_R'], 'net_pnl': m['net_pnl']})
    ok = [s for s in scores if s['trades'] >= min_trades and s['expectancy_R'] is not None]
    if not ok:
        return base, scores
    best = max(ok, key=lambda s: (s['expectancy_R'], s['trades']))
    return replace(base, **best['params']), scores


def walk_forward(df: pd.DataFrame, base: Config, train_months=6, test_months=2, embargo_days=1,
                 grid=None, min_trades=10) -> dict:
    base.validate()
    grid = DEFAULT_GRID if grid is None else grid
    folds = make_folds(df['date'].tolist(), train_months, test_months, embargo_days)
    report = {'status': 'RESEARCH_ONLY_WALK_FORWARD', 'grid': grid, 'min_trades_for_selection': min_trades,
              'embargo_days': embargo_days, 'folds': [], 'errors': []}
    oos_sel, oos_base = [], []
    for k, fo in enumerate(folds):
        try:
            tr = _slice(df, fo['train_start'], fo['train_end'])
            te = _slice(df, fo['test_start'], fo['test_end'])
            if te.empty or tr.empty:
                report['folds'].append({**fo, 'status': 'EMPTY_WINDOW'}); continue
            assert tr['date'].max() < te['date'].min(), 'temporal leakage: train overlaps test'
            chosen, scores = select_on_train(tr, base, grid, min_trades)
            r_sel = backtest(te, chosen); r_base = backtest(te, base)
            for t in r_sel['trades']: t['fold'] = k
            for t in r_base['trades']: t['fold'] = k
            oos_sel += r_sel['trades']; oos_base += r_base['trades']
            report['folds'].append({**fo, 'status': 'OK', 'chosen': {g: getattr(chosen, g) for g in grid},
                                    'selected_by': 'train_expectancy_R' if chosen is not base else 'baseline_insufficient_train_trades',
                                    'train_scores': scores,
                                    'test_selected': r_sel['metrics'], 'test_baseline': r_base['metrics'],
                                    'test_quality': r_sel['data_quality']})
        except Exception as e:  # report, never hide
            report['errors'].append({'fold': k, **fo, 'error': repr(e), 'trace': traceback.format_exc(limit=3)})
    def summ(tr):
        p = pd.Series([t['net_pnl'] for t in tr], dtype=float)
        R = pd.Series([t['net_pnl'] / t['planned_loss_usd'] for t in tr], dtype=float)
        return {'trades': len(tr), 'net_pnl_usd': float(p.sum()), 'win_rate': float((p > 0).mean()) if len(p) else None,
                'expectancy_R': float(R.mean()) if len(R) else None,
                'profit_factor': float(p[p > 0].sum() / -p[p < 0].sum()) if (p < 0).any() else None,
                'gapped_stops': sum(t['exit_reason'] == 'STOP_GAP' for t in tr)}
    report['oos_selected'] = summ(oos_sel); report['oos_baseline'] = summ(oos_base)
    report['oos_trades_selected'] = oos_sel; report['oos_trades_baseline'] = oos_base
    return report


def main():
    ap = argparse.ArgumentParser(description='Walk-forward, research only')
    ap.add_argument('--data', type=Path, required=True); ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--train-months', type=int, default=6); ap.add_argument('--test-months', type=int, default=2)
    ap.add_argument('--embargo-days', type=int, default=1); ap.add_argument('--min-trades', type=int, default=10)
    ap.add_argument('--until', default=None, help='last date used (YYYY-MM-DD); keep the HOLDOUT out of walk-forward')
    a = ap.parse_args()
    cfg = Config(**json.loads(a.config.read_text(encoding='utf-8')))
    df = read_bars(a.data, cfg)
    if a.until:
        df = df.loc[df['date'] <= a.until].reset_index(drop=True)
    rep = walk_forward(df, cfg, a.train_months, a.test_months, a.embargo_days, min_trades=a.min_trades)
    rep['provenance'] = {'data_sha256': sha256(a.data.read_bytes()).hexdigest(),
                         'config_sha256': sha256(a.config.read_bytes()).hexdigest(), 'config': asdict(cfg),
                         'until': a.until, 'independent_oos_validation': False, 'live_order_connections': False}
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rep.pop('oos_trades_selected')).to_csv(a.out / 'oos_trades_selected.csv', index=False)
    pd.DataFrame(rep.pop('oos_trades_baseline')).to_csv(a.out / 'oos_trades_baseline.csv', index=False)
    (a.out / 'walk_forward_report.json').write_text(json.dumps(rep, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'folds': len(rep['folds']), 'errors': len(rep['errors']),
                      'oos_selected': rep['oos_selected'], 'oos_baseline': rep['oos_baseline']}, default=str))


if __name__ == '__main__':
    main()
