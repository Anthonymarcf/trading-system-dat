"""V3.2.2 owner round 2: new strategy families D/E, PBO, pre-registered parameter search. Synthetic only."""
import json, sys, tempfile, unittest
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_backtest as mod
import param_search as ps
from research_registry import ResearchRegistry
from stats_validation import pbo_cscv
from test_v322_risk_and_strategies import cfg


def row(**kw):
    base = dict(valid_session=True, orb_complete=True, vwap=100., orb_h=102., orb_l=98., open=101., high=103.5, low=100.5,
                close=103., prev_close=101.5, dev_z=np.nan, sess_idx=71, session_bars=78, orb_ret=0.01, hh_n=102.5, ll_n=101.0)
    base.update(kw); return pd.Series(base)


class NewFamilies(unittest.TestCase):
    def test_D_enters_30_min_before_close_in_direction_of_first_30_min(self):
        c = cfg(strategy='D_INTRADAY_MOMENTUM')
        self.assertEqual(mod.plan_trade(row(), c), (1, 99.0, 111.0))
        self.assertEqual(mod.plan_trade(row(orb_ret=-0.01), c)[0], -1)
        self.assertIsNone(mod.plan_trade(row(sess_idx=70), c))
        self.assertIsNone(mod.plan_trade(row(orb_ret=0.0), c))

    def test_E_requires_squeeze_and_break_on_vwap_side(self):
        c = cfg(strategy='E_SQUEEZE_BREAKOUT')
        d, stop, target = mod.plan_trade(row(), c)
        self.assertEqual((d, stop), (1, 101.0)); self.assertAlmostEqual(target, 103 + 2 * 2)
        self.assertIsNone(mod.plan_trade(row(hh_n=104.0, ll_n=100.0), c))  # range 4 > 0.6*4: no squeeze
        self.assertIsNone(mod.plan_trade(row(vwap=104.0), c))              # wrong side of VWAP

    def test_rolling_range_excludes_current_bar(self):
        from test_core import make_bars
        b = make_bars(); f = mod.compute_features(b[[c for c in b.columns if c in
              ('timestamp', 'open', 'high', 'low', 'close', 'volume', 'date', 'clock')]], cfg())
        v = f[f.valid_session & (f.sess_idx >= 12)]
        self.assertGreater(len(v), 0)
        for i in v.index[:5]:
            self.assertTrue(f.loc[i, 'hh_n'] == f.loc[i - 12:i - 1, 'high'].max())

    def test_bad_parameters_rejected(self):
        with self.assertRaises(ValueError):
            cfg(strategy='E_SQUEEZE_BREAKOUT', e_lookback=1.5).validate()


class Overfitting(unittest.TestCase):
    def test_pbo_low_for_a_truly_better_column_high_for_noise(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(0, 1, (400, 10))
        self.assertGreater(pbo_cscv(noise), 0.2)
        good = noise.copy(); good[:, 3] += 0.8
        self.assertLess(pbo_cscv(good), 0.05)
        self.assertIsNone(pbo_cscv(noise[:, :1]))


class Search(unittest.TestCase):
    def test_risk_parameters_cannot_be_optimised(self):
        for k in ('order_budget_usd', 'stop_budget_fraction', 'daily_loss_fraction', 'commission_per_side'):
            with self.assertRaises(PermissionError):
                ps.validate_grid('C_VWAP_ZREVERSION', {k: [1]})
        with self.assertRaises(ValueError):
            ps.validate_grid('NO_TRADE', {'c_entry_z': [2]})

    def test_every_combination_is_a_registered_trial_and_no_data_abstains(self):
        from test_core import make_bars
        b = make_bars()
        base = cfg(allocation_mode='NOTIONAL', broker_spec_verified=False, margin_per_unit_usd=None,
                   quantity_step=0.0001, min_quantity=0.0001, max_quantity=1000)
        with tempfile.TemporaryDirectory() as w:
            p = Path(w) / 'b.csv'; b[['timestamp', 'open', 'high', 'low', 'close', 'volume']].to_csv(p, index=False)
            df = mod.read_bars(p, base)
            reg = ResearchRegistry(Path(w) / 'r.jsonl')
            splits = {'TRAIN': 'x', 'VALIDATION': 'y', 'HOLDOUT': 'z'}
            d0 = sorted(df['date'].unique())
            out = ps.search(df, base, reg, splits, d0[0], d0[-1], {'C_VWAP_ZREVERSION': {'c_entry_z': [1.5, 2.0, 3.0]}},
                            'a' * 64, 'b' * 64, min_train_trades=1000)
            self.assertEqual(reg.n_trials(), 3)
            self.assertIsNone(out[0]['frozen_params']); self.assertIn(out[0]['verdict'], ('NO_DATA_NO_TRADE', 'NO_EDGE_NO_TRADE'))
            reg.verify()



class StopFillStress(unittest.TestCase):
    def test_bar_extreme_mode_fills_at_bar_low_for_longs(self):
        self.assertEqual(mod.exit_fill_price(100, 101, 97, 98.5, 110, 1, 0.0), ('STOP', 98.5))
        self.assertEqual(mod.exit_fill_price(100, 101, 97, 98.5, 110, 1, 0.0, 'BAR_EXTREME'), ('STOP', 97))
        self.assertEqual(mod.exit_fill_price(100, 103, 99, 102, 90, -1, 0.0, 'BAR_EXTREME'), ('STOP', 103))
        with self.assertRaises(ValueError):
            cfg(stop_fill_mode='OPTIMISTIC').validate()


if __name__ == '__main__':
    unittest.main()
