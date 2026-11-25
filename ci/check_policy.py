#!/usr/bin/env python3
"""Guardia de politica: falla si alguien cambio los limites fijados por el propietario.

Los valores esperados estan escritos AQUI y en el contrato con su SHA-256. Cambiar el contrato y su .sha256
a la vez no basta: tambien hay que cambiar este archivo, y ese cambio queda en el historial de git.
No cambiar sin autorizacion explicita del propietario (decisiones del 2026-11-15)."""
import hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY_SHA256 = 'e1b8cb1d5d59512eb65df6f139a8babe0afb7194df059236d196e28087d36a0e'
EXPECTED_CONFIG = {
    'initial_equity': 5000.0, 'order_budget_usd': 70.0, 'stop_budget_fraction': 0.5,  # 70 x 0.5 = 35 USD
    'allocation_mode': 'NOTIONAL', 'min_net_rr': 1.5, 'max_trades_per_day': 2,
    'mode': 'RESEARCH_ONLY', 'allow_live': False,
}
SPLITS = {'--train-end': '2025-10-31', '--validation-end': '2026-04-30'}
errors = []

pol = ROOT / 'CONTRATOS' / 'risk_policy_v321.json'
got = hashlib.sha256(pol.read_bytes()).hexdigest()
lock = (ROOT / 'CONTRATOS' / 'risk_policy_v321.sha256').read_text().split()[0]
if got != POLICY_SHA256 or lock != POLICY_SHA256:
    errors.append(f'risk_policy_v321.json alterado: {got} (esperado {POLICY_SHA256}, lock {lock})')
p = json.loads(pol.read_text(encoding='utf-8'))
if p['budget']['limit_usd'] != 70 or p['budget']['basis'] != 'NOMINAL':
    errors.append('limite nominal distinto de 70 USD NOMINAL')
if p['risk']['max_planned_stop_loss_per_order_usd'] != 35 or not p['risk']['stop_loss_includes_costs']:
    errors.append('perdida maxima por orden distinta de 35 USD con costes')
if p['flags']['live_trading_enabled']:
    errors.append('live_trading_enabled debe ser false')

for name in ('config_xauusd_dukascopy.json', 'config_nas100_dukascopy.json'):
    cfg = json.loads((ROOT / 'CODIGO_PYTHON' / name).read_text(encoding='utf-8'))
    for k, v in EXPECTED_CONFIG.items():
        if cfg.get(k) != v:
            errors.append(f'{name}: {k}={cfg.get(k)!r}, esperado {v!r}')
    if cfg['order_budget_usd'] * cfg['stop_budget_fraction'] > 35.0:
        errors.append(f'{name}: perdida planificada > 35 USD')

src = (ROOT / 'CODIGO_PYTHON' / 'run_real_pipeline.py').read_text(encoding='utf-8')
for flag, date in SPLITS.items():
    if not re.search(rf"'{flag}',default='{date}'", src):
        errors.append(f'run_real_pipeline.py: {flag} ya no es {date} (holdout pre-registrado)')

if errors:
    print('POLITICA ALTERADA, NO SE CORRE NADA:'); [print(' -', e) for e in errors]; sys.exit(1)
print(json.dumps({'policy_sha256': got, 'nominal_usd': 70, 'max_loss_usd': 35, 'holdout_after': '2026-04-30',
                  'ok': True}))
