#!/usr/bin/env python3
"""D02 autonomous research cycle (OBSERVAR -> HIPOTESIS -> PLAN -> SANDBOX -> BACKTEST -> REVISION).

Runs every PRE-REGISTERED hypothesis (A, B, C and the NO_TRADE baseline) on the same bars with the
same costs, evaluates only the VALIDATION window (rules are fixed, nothing is fitted on it), records
each run in the research registry and writes an OOS ranking with uncertainty. The HOLDOUT is never
read unless --open-holdout is passed, and then only for hypotheses already marked
CANDIDATE_FOR_REVIEW. No broker, no orders; promotion is a Committee + D03 decision, not this script.

  python research_runner.py --data bars.csv --config config_xauusd_dukascopy.json --out research_out
"""
from __future__ import annotations
import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from research_registry import ResearchRegistry, RegistryError
from run_backtest import Config, backtest, read_bars
from stats_validation import evaluate, sharpe

HERE = Path(__file__).resolve().parent
HYPOTHESES = {
    'H-A-ORB-MOMENTUM-v1': ('A_ORB_MOMENTUM', 'First close beyond the 30-min opening range in the direction of VWAP continues; stop at ORB midpoint, target 2R from signal close.'),
    'H-B-SWEEP-FVG-VWAP-v1': ('B_SWEEP_FVG_VWAP', 'Liquidity sweep of the ORB extreme with a recent opposite FVG reverts to the frozen session VWAP.'),
    'H-C-VWAP-ZREV-v1': ('C_VWAP_ZREVERSION', 'A bar closing back toward VWAP after |z|>=2 deviation reverts to the frozen VWAP; stop beyond the bar.'),
    'H-D-INTRADAY-MOMENTUM-v1': ('D_INTRADAY_MOMENTUM', 'The sign of the first-30-minute session return predicts the last 30 minutes; enter 30 min before the close, exit at the close.'),
    'H-E-SQUEEZE-BREAKOUT-v1': ('E_SQUEEZE_BREAKOUT', 'A close beyond the range of the last 12 bars, when that range is <= 0.6 of the ORB width and on the VWAP side, continues; stop at the opposite end.'),
    'H-0-NO-TRADE': ('NO_TRADE', 'Abstention baseline: zero trades, zero risk.'),
}


def code_sha() -> str:
    h = hashlib.sha256()
    for f in sorted(['run_backtest.py', 'stats_validation.py', 'research_runner.py', 'param_search.py']):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()


def spec_for(hid, strat, desc, cfg: Config, splits: dict) -> dict:
    return {'hypothesis': desc, 'rules': {'strategy': strat, 'min_net_rr': cfg.min_net_rr, 'a_target_r': cfg.a_target_r,
                                          'c_entry_z': cfg.c_entry_z, 'd_target_r': cfg.d_target_r,
                                          'e_lookback': cfg.e_lookback, 'e_squeeze': cfg.e_squeeze, 'e_target_r': cfg.e_target_r, 'max_hold_bars': cfg.max_hold_bars,
                                          'session': [cfg.session_start, cfg.session_end, cfg.timezone]},
            'symbol': cfg.symbol, 'timeframe': f'{cfg.bar_minutes}m',
            'costs': {'spread': 'observed bid/ask column if present else %.4f' % cfg.entry_spread_points,
                      'slippage_per_side': cfg.slippage_points_per_side, 'commission_per_side': cfg.commission_per_side,
                      'pct_notional_per_side': cfg.cost_pct_notional_per_side},
            'primary_metric': 'expectancy_R_net_on_VALIDATION', 'splits': splits,
            'selection_criterion': 'All TARGETS in stats_validation must pass; otherwise NO_TRADE. No parameter is tuned on VALIDATION or HOLDOUT.'}


def run(data: Path, config: Path, out: Path, train_end: str, validation_end: str, open_holdout=False) -> dict:
    base = Config(**json.loads(config.read_text(encoding='utf-8'))); base.validate()
    df = read_bars(data, base); dsha = hashlib.sha256(data.read_bytes()).hexdigest()
    splits = {'TRAIN': f'<= {train_end}', 'VALIDATION': f'({train_end}, {validation_end}]', 'HOLDOUT': f'> {validation_end}'}
    out.mkdir(parents=True, exist_ok=True)
    reg = ResearchRegistry(out / 'research_registry.jsonl'); csha = code_sha()
    val = df.loc[(df['date'] > train_end) & (df['date'] <= validation_end)].reset_index(drop=True)
    ranking = []; trial_srs = []
    for hid, (strat, desc) in HYPOTHESES.items():
        cfg = replace(base, strategy=strat)
        try:
            reg.preregister(hid, spec_for(hid, strat, desc, cfg, splits))
        except RegistryError:
            pass  # already pre-registered in an earlier run: spec hash is kept, trial count grows
        res = backtest(val, cfg) if not val.empty else {'trades': []}
        R = [t['net_pnl'] / t['planned_loss_usd'] for t in res['trades']]
        if len(R) > 1:
            trial_srs.append(sharpe(R))
        ranking.append({'hypothesis_id': hid, 'strategy': strat, 'R': R,
                        'gapped_stops': sum(t['exit_reason'] == 'STOP_GAP' for t in res['trades'])})
    n_trials = max(1, reg.n_trials() + len(HYPOTHESES))
    table = []
    for r in ranking:
        ev = evaluate(r['R'], n_trials=n_trials, trial_srs=trial_srs or None)
        if r['strategy'] == 'NO_TRADE':
            ev['verdict'] = 'BASELINE_ABSTENTION'
        reg.record_result(r['hypothesis_id'], dataset_sha256=dsha, code_sha256=csha,
                          params={'strategy': r['strategy']}, seed=base.seed, period={'VALIDATION': splits['VALIDATION']},
                          metrics={k: v for k, v in ev.items() if k != 'targets'},
                          verdict=ev['verdict'] if ev['verdict'] != 'BASELINE_ABSTENTION' else 'NO_DATA_NO_TRADE')
        table.append({'hypothesis_id': r['hypothesis_id'], **{k: ev[k] for k in (
            'n_trades', 'expectancy_R', 'profit_factor', 'win_rate', 'dsr', 'ci95_mean_R_block_bootstrap',
            'cvar95_R', 'max_drawdown_R', 'p_ruin_minus20R', 'verdict', 'fails')}, 'gapped_stops': r['gapped_stops']})
    holdout = 'NOT_OPENED'
    if open_holdout:
        cands = [t for t in table if t['verdict'] == 'CANDIDATE_FOR_REVIEW']
        holdout = 'NO_CANDIDATES_HOLDOUT_KEPT_SEALED' if not cands else 'OPENED_FOR: ' + ','.join(c['hypothesis_id'] for c in cands)
    reg.verify()
    report = {'status': 'RESEARCH_ONLY', 'dataset_sha256': dsha, 'code_sha256': csha, 'n_trials_total': n_trials,
              'validation_bars': int(len(val)), 'holdout': holdout, 'ranking': table,
              'overall': 'CANDIDATE_FOR_REVIEW' if any(t['verdict'] == 'CANDIDATE_FOR_REVIEW' for t in table) else
                         ('NO_DATA_NO_TRADE' if val.empty else 'NO_EDGE_NO_TRADE'),
              'note': 'No ranking winner is declared without passing all targets. Promotion needs Committee + D03.'}
    (out / 'ranking_oos.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True); ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--train-end', default='2025-10-31'); ap.add_argument('--validation-end', default='2026-04-30')
    ap.add_argument('--open-holdout', action='store_true')
    a = ap.parse_args()
    rep = run(a.data, a.config, a.out, a.train_end, a.validation_end, a.open_holdout)
    print(json.dumps({'overall': rep['overall'], 'ranking': [{k: t[k] for k in ('hypothesis_id', 'n_trades', 'expectancy_R', 'verdict')} for t in rep['ranking']]}, default=str))
