"""MetaTrader 5 READ-ONLY adapter (V3.2.2, stage MT5_READ_ONLY). Feature-flagged, off by default.

- Wraps an injected `MetaTrader5` module (or a fake in tests) and exposes ONLY read calls.
- Any trading call (order_send, order_check, positions close, ...) raises PermissionError,
  even if the underlying module has it. There is no code path that reaches it.
- Credentials are read from environment variables on the user's machine only; never written,
  logged or included in repr. Nothing here is usable with XTB: XTB does not offer MT5.
"""
from __future__ import annotations
import os
import re
from datetime import datetime, timezone

READ_ONLY_CALLS = frozenset({'initialize', 'shutdown', 'last_error', 'terminal_info', 'account_info',
                             'symbols_get', 'symbol_info', 'symbol_info_tick', 'positions_get', 'orders_get',
                             'history_deals_get', 'history_orders_get', 'copy_rates_range', 'copy_ticks_range'})
TRADING_CALLS = frozenset({'order_send', 'order_check', 'order_calc_margin', 'order_calc_profit',
                           'symbol_select', 'market_book_add'})
SEMANTIC = {'NAS100': ('NAS100', 'US100', 'USTEC', 'NDX100', 'USTECH100', 'NQ100'), 'XAUUSD': ('XAUUSD', 'GOLD')}
SLOT_STATES = ('DISCONNECTED', 'CONNECTING_READ_ONLY', 'READ_ONLY_READY', 'STALE', 'ERROR')


def flag_enabled(env=os.environ) -> bool:
    return env.get('MT5_READONLY_ENABLED', '0') == '1'


def normalize_symbol(broker_symbol: str) -> str | None:
    base = re.sub(r'[._\-]?(m|pro|raw|ecn|cash|i|c|z)$', '', broker_symbol.strip(), flags=re.I).upper()
    base = re.sub(r'[^A-Z0-9]', '', base)
    for sem, names in SEMANTIC.items():
        if base in names:
            return sem
    return None


class MT5ReadOnly:
    def __init__(self, mt5_module, env=os.environ, stale_tick_max_seconds: float = 5.0, clock=None):
        if not flag_enabled(env):
            raise PermissionError('MT5 read-only adapter disabled (set MT5_READONLY_ENABLED=1 on your PC)')
        object.__setattr__(self, '_m', mt5_module)
        object.__setattr__(self, '_env', env)
        object.__setattr__(self, 'stale', stale_tick_max_seconds)
        object.__setattr__(self, 'clock', clock or (lambda: datetime.now(timezone.utc).timestamp()))
        object.__setattr__(self, 'state', 'DISCONNECTED')

    def __repr__(self):
        return f'MT5ReadOnly(state={self.state})'

    def __getattr__(self, name):
        if name in TRADING_CALLS or name.startswith('order'):
            raise PermissionError(f'{name} is blocked: MT5 adapter is READ-ONLY in V3.2.2')
        raise AttributeError(name)

    def _call(self, name, *a, **k):
        if name not in READ_ONLY_CALLS:
            raise PermissionError(f'{name} not in read-only allowlist')
        return getattr(self._m, name)(*a, **k)

    def connect(self):
        object.__setattr__(self, 'state', 'CONNECTING_READ_ONLY')
        login = self._env.get('MT5_LOGIN'); server = self._env.get('MT5_SERVER'); pwd = self._env.get('MT5_PASSWORD')
        kwargs = {} if not login else {'login': int(login), 'server': server, 'password': pwd}
        ok = self._call('initialize', **kwargs)
        object.__setattr__(self, 'state', 'READ_ONLY_READY' if ok else 'ERROR')
        return self.state

    def account(self) -> dict:
        a = self._call('account_info')
        return {'currency': a.currency, 'balance': a.balance, 'equity': a.equity, 'margin_free': a.margin_free,
                'leverage': a.leverage, 'trade_mode': a.trade_mode}  # login/name deliberately omitted

    def symbol_spec(self, broker_symbol: str) -> dict:
        s = self._call('symbol_info', broker_symbol)
        if s is None:
            raise LookupError(broker_symbol)
        return {'semantic_symbol': normalize_symbol(broker_symbol), 'broker_symbol': broker_symbol,
                'contract_size': s.trade_contract_size, 'volume_min': s.volume_min, 'volume_max': s.volume_max,
                'volume_step': s.volume_step, 'tick_size': s.trade_tick_size, 'tick_value': s.trade_tick_value,
                'stops_level': s.trade_stops_level, 'freeze_level': s.trade_freeze_level,
                'currency_profit': s.currency_profit, 'currency_margin': s.currency_margin,
                'spread_points': s.spread, 'status': 'READ_FROM_TERMINAL_NOT_VERIFIED'}

    def feed_status(self, broker_symbol: str) -> dict:
        t = self._call('symbol_info_tick', broker_symbol)
        if t is None:
            object.__setattr__(self, 'state', 'STALE')
            return {'state': 'STALE', 'age_seconds': None}
        age = self.clock() - float(t.time)
        st = 'STALE' if age > self.stale else 'READ_ONLY_READY'
        object.__setattr__(self, 'state', st)
        return {'state': st, 'age_seconds': age, 'bid': t.bid, 'ask': t.ask,
                'quote_received_at_utc': datetime.fromtimestamp(float(t.time), timezone.utc).isoformat()}

    def positions(self):
        return list(self._call('positions_get') or [])
