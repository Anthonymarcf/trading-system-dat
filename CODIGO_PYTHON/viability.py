#!/usr/bin/env python3
"""Can the owner's limits hold ONE minimum-size contract? If not, the system abstains and says why.

Owner policy (2026-11-15): US$70 is the maximum NOTIONAL value of a position (not margin), planned loss
<= US$35 including costs. If the broker's minimum size breaks either limit, NO trade is taken and the
alternatives below are reported. This module never relaxes a limit: changing one needs the owner's authorization.
RESEARCH ONLY: no orders.

  python viability.py --price 4000 --min-units 0.01 --stop-distance 15 --unit-value 1 --cost-per-unit 0.5
"""
from __future__ import annotations
import argparse
import json
import math

NOTIONAL_LIMIT_USD = 70.0
MAX_PLANNED_LOSS_USD = 35.0


def check(price: float, min_units: float, stop_distance: float, unit_value: float = 1.0, cost_per_unit: float = 0.0,
          notional_limit: float = NOTIONAL_LIMIT_USD, loss_limit: float = MAX_PLANNED_LOSS_USD) -> dict:
    """price: instrument price; min_units: smallest tradable size in units of the instrument (e.g. 0.01 lot of
    100 oz = 1 oz); unit_value: USD per 1.0 price point per unit; stop_distance in price points; cost_per_unit in USD."""
    vals = (price, min_units, stop_distance, unit_value)
    if not all(math.isfinite(v) and v > 0 for v in vals) or cost_per_unit < 0:
        return {'decision': 'ABSTAIN', 'reasons': ['INVALID_INPUT'], 'alternatives': []}
    notional = min_units * price * unit_value
    loss = min_units * (stop_distance * unit_value + cost_per_unit)
    reasons = []
    if notional > notional_limit:
        reasons.append(f'NOTIONAL_MIN_{notional:.2f}_EXCEEDS_{notional_limit:.0f}')
    if loss > loss_limit:
        reasons.append(f'PLANNED_LOSS_MIN_{loss:.2f}_EXCEEDS_{loss_limit:.0f}')
    out = {'decision': 'ABSTAIN' if reasons else 'FEASIBLE', 'min_size_notional_usd': round(notional, 2),
           'min_size_planned_loss_usd': round(loss, 2), 'reasons': reasons, 'alternatives': []}
    if reasons:
        alt = out['alternatives']
        max_units = min(notional_limit / (price * unit_value), loss_limit / (stop_distance * unit_value + cost_per_unit))
        alt.append(f'A product whose minimum size is <= {max_units:.6f} units (fractional CFD, micro contract or ETF) '
                   f'would fit the current limits.')
        if notional > notional_limit:
            alt.append(f'Raising the notional limit to at least US${math.ceil(notional)} fits the minimum size. Needs the owner\'s authorization.')
        if loss > loss_limit:
            alt.append(f'The stop would have to be <= {(loss_limit / min_units - cost_per_unit) / unit_value:.2f} points '
                       f'(or the loss limit raised to US${math.ceil(loss)}, with the owner\'s authorization).')
        alt.append('Keep researching on Dukascopy data in fractional units; do not trade until a verified contract spec fits.')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--price', type=float, required=True); ap.add_argument('--min-units', type=float, required=True)
    ap.add_argument('--stop-distance', type=float, required=True); ap.add_argument('--unit-value', type=float, default=1.0)
    ap.add_argument('--cost-per-unit', type=float, default=0.0)
    a = ap.parse_args(argv)
    print(json.dumps(check(a.price, a.min_units, a.stop_distance, a.unit_value, a.cost_per_unit), indent=2))


if __name__ == '__main__':
    main()
