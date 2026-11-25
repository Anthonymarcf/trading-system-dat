#!/usr/bin/env python3
"""D02 Autonomous Alpha Discovery: pre-registered parameter search, TRAIN only, then ONE validation look.

For each strategy family in GRIDS (or in a --proposals JSON written by D02 for new ideas):
 1. pre-register the grid (rules, costs, splits, selection rule) in the research registry;
 2. backtest every combination on TRAIN and record each one as a trial (so the Deflated Sharpe knows
    how many tries were made, failures included);
 3. estimate the Probability of Backtest Overfitting (CSCV) on TRAIN daily R;
 4. freeze the best TRAIN combination (highest per-trade Sharpe with >= --min-train-trades);
 5. evaluate that single frozen combination on VALIDATION with the full stats_validation targets.
The HOLDOUT is never read. A CANDIDATE_FOR_REVIEW goes to the Trading Committee; D03 can veto it.
Nothing here can change risk limits, approve itself or trade. RESEARCH ONLY.

  python param_search.py --data bars.csv --config config_xauusd_dukascopy.json --out research_out
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from research_registry import ResearchRegistry, RegistryError
from research_runner import code_sha
from run_backtest import STRATEGIES, Config, backtest, read_bars
from stats_validation import evaluate, pbo_cscv, sharpe

GRIDS = {
    'A_ORB_MOMENTUM': {'a_target_r': [1.5, 2.0, 3.0], 'max_hold_bars': [12, 24]},
    'B_SWEEP_FVG_VWAP': {'fvg_age_bars': [6, 12, 24], 'min_net_rr': [1.5, 2.0]},
    'C_VWAP_ZREVERSION': {'c_entry_z': [1.5, 2.0, 2.5, 3.0]},
    'D_INTRADAY_MOMENTUM': {'d_target_r': [1.0, 2.0, 3.0]},
    'E_SQUEEZE_BREAKOUT': {'e_lookback': [6, 12, 24], 'e_squeeze': [0.4, 0.6, 0.8], 'e_target_r': [1.5, 2.5]},
}
# Risk and sizing fields are NOT searchable: the owner's limits are fixed.
FORBIDDEN_PARAMS = {'stop_fill_mode', 'initial_equity', 'order_budget_usd', 'stop_budget_fraction', 'max_risk_equity_fraction',
                    'daily_loss_fraction', 'budget_profit_step_usd', 'budget_increase_step_usd', 'budget_ceiling_usd',
                    'max_trades_per_day', 'allocation_mode', 'margin_per_unit_usd', 'allow_live', 'mode',
                    'entry_spread_points', 'slippage_points_per_side', 'commission_per_side',
                    'cost_pct_notional_per_side', 'min_quantity', 'quantity_step', 'max_notional_fraction_of_equity'}


def validate_grid(strategy: str, grid: dict) -> None:
    names = {f.name for f in fields(Config)}
    if strategy not in STRATEGIES or strategy == 'NO_TRADE':
        raise ValueError(f'{strategy} is not an implemented strategy')
    for k, vals in grid.items():
        if k in FORBIDDEN_PARAMS:
            raise PermissionError(f'{k} is a risk/cost parameter fixed by the owner; it cannot be optimised')
        if k not in names or not vals:
            raise ValueError(f'unknown or empty parameter {k}')


def combos(grid: dict):
    keys = sorted(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, vals))


def r_of(res) -> list[float]:
    return [t['net_pnl'] / t['planned_loss_usd'] for t in res['trades']]


def daily_r(res, dates) -> pd.Series:
    s = pd.Series(0.0, index=pd.Index(sorted(dates)))
    for t in res['trades']:
        d = str(t.get('date', ''))
        if d in s.index:
            s[d] += t['net_pnl'] / t['planned_loss_usd']
    return s


def search(df: pd.DataFrame, base: Config, reg: ResearchRegistry, splits: dict, train_end: str, validation_end: str,
           grids: dict, dsha: str, csha: str, min_train_trades: int = 30) -> list[dict]:
    train = df.loc[df['date'] <= train_end].reset_index(drop=True)
    val = df.loc[(df['date'] > train_end) & (df['date'] <= validation_end)].reset_index(drop=True)
    tdates = sorted(train['date'].unique())
    out = []; all_train_srs = []
    for strat, grid in grids.items():
        validate_grid(strat, grid)
        hid = f'H-{strat}-GRID-v1'
        spec = {'hypothesis': f'Parameter grid for {strat}', 'rules': {'strategy': strat, 'grid': grid},
                'symbol': base.symbol, 'timeframe': f'{base.bar_minutes}m',
                'costs': {'spread': base.entry_spread_points, 'slippage_per_side': base.slippage_points_per_side,
                          'commission_per_side': base.commission_per_side},
                'primary_metric': 'expectancy_R_net_on_VALIDATION', 'splits': splits,
                'selection_criterion': f'max per-trade Sharpe on TRAIN with >= {min_train_trades} trades; one VALIDATION look'}
        try:
            reg.preregister(hid, spec)
        except RegistryError:
            pass
        rows = []; cols = []
        for p in combos(grid):
            cfg = replace(base, strategy=strat, **p); cfg.validate()
            res = backtest(train, cfg) if not train.empty else {'trades': []}
            R = r_of(res); sr = sharpe(R) if len(R) > 1 else float('nan')
            if math.isfinite(sr):
                all_train_srs.append(sr)
            reg.record_result(hid, dataset_sha256=dsha, code_sha256=csha, params=p, seed=base.seed,
                              period={'TRAIN': splits['TRAIN']},
                              metrics={'n_trades': len(R), 'sharpe_per_trade': sr,
                                       'expectancy_R': float(np.mean(R)) if R else None},
                              verdict='NO_DATA_NO_TRADE' if not R else 'NO_EDGE_NO_TRADE')  # TRAIN never promotes
            rows.append({'params': p, 'n_trades': len(R), 'sharpe': sr}); cols.append(daily_r(res, tdates).to_numpy())
        pbo = pbo_cscv(np.column_stack(cols)) if len(cols) > 1 and len(tdates) >= 8 else None
        ok = [r for r in rows if r['n_trades'] >= min_train_trades and math.isfinite(r['sharpe'])]
        if not ok:
            out.append({'strategy': strat, 'combinations': len(rows), 'pbo_train': pbo, 'frozen_params': None,
                        'verdict': 'NO_DATA_NO_TRADE' if all(r['n_trades'] == 0 for r in rows) else 'NO_EDGE_NO_TRADE',
                        'reason': f'no combination reached {min_train_trades} TRAIN trades'})
            continue
        best = max(ok, key=lambda r: r['sharpe'])
        cfg = replace(base, strategy=strat, **best['params'])
        Rv = r_of(backtest(val, cfg)) if not val.empty else []
        n_trials = max(1, reg.n_trials())
        ev = evaluate(Rv, n_trials=n_trials, trial_srs=all_train_srs or None)
        # Stress test: same frozen rules, stops filled at the bar extreme. A candidate must survive it.
        Rs = r_of(backtest(val, replace(cfg, stop_fill_mode='BAR_EXTREME'))) if not val.empty else []
        stress_exp = float(np.mean(Rs)) if Rs else None
        if ev['verdict'] == 'CANDIDATE_FOR_REVIEW' and (stress_exp is None or stress_exp <= 0):
            ev['fails'] = ev['fails'] + ['FAILS_STOP_FILL_STRESS']
            ev['verdict'] = 'NO_EDGE_NO_TRADE'
        if pbo is not None and pbo > 0.5:
            ev['fails'] = ev['fails'] + ['PBO_ABOVE_0.5']
            ev['verdict'] = 'NO_EDGE_NO_TRADE'
        reg.record_result(hid, dataset_sha256=dsha, code_sha256=csha, params=best['params'], seed=base.seed,
                          period={'VALIDATION': splits['VALIDATION']},
                          metrics={k: v for k, v in ev.items() if k != 'targets'}, verdict=ev['verdict'])
        out.append({'strategy': strat, 'combinations': len(rows), 'pbo_train': pbo, 'frozen_params': best['params'],
                    'stress_expectancy_R_bar_extreme_stops': stress_exp,
                    'train_sharpe': best['sharpe'], 'train_trades': best['n_trades'],
                    **{k: ev[k] for k in ('n_trades', 'expectancy_R', 'profit_factor', 'dsr', 'ci95_mean_R_block_bootstrap',
                                          'cvar95_R', 'max_drawdown_R', 'verdict', 'fails')}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True); ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--train-end', default='2025-10-31'); ap.add_argument('--validation-end', default='2026-04-30')
    ap.add_argument('--proposals', type=Path, help='JSON {strategy: {param: [values]}} written by D02 for new ideas')
    ap.add_argument('--min-train-trades', type=int, default=30)
    a = ap.parse_args(argv)
    base = Config(**json.loads(a.config.read_text(encoding='utf-8'))); base.validate()
    df = read_bars(a.data, base)
    import hashlib
    dsha = hashlib.sha256(a.data.read_bytes()).hexdigest()
    splits = {'TRAIN': f'<= {a.train_end}', 'VALIDATION': f'({a.train_end}, {a.validation_end}]', 'HOLDOUT': f'> {a.validation_end}'}
    grids = dict(GRIDS)
    if a.proposals:
        grids.update(json.loads(a.proposals.read_text(encoding='utf-8')))
    a.out.mkdir(parents=True, exist_ok=True)
    reg = ResearchRegistry(a.out / 'research_registry.jsonl')
    res = search(df, base, reg, splits, a.train_end, a.validation_end, grids, dsha, code_sha(), a.min_train_trades)
    reg.verify()
    report = {'status': 'RESEARCH_ONLY', 'holdout': 'NOT_READ', 'n_trials_total': reg.n_trials(), 'results': res,
              'overall': 'CANDIDATE_FOR_REVIEW' if any(r['verdict'] == 'CANDIDATE_FOR_REVIEW' for r in res) else 'NO_EDGE_NO_TRADE',
              'next_step': 'Candidates go to the Trading Committee (quorum 3, D03 approval required, D03 veto binding).'}
    (a.out / 'param_search_report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'overall': report['overall'], 'n_trials_total': report['n_trials_total'],
                      'results': [{k: r.get(k) for k in ('strategy', 'frozen_params', 'n_trades', 'verdict')} for r in res]}, default=str))


if __name__ == '__main__':
    main()
