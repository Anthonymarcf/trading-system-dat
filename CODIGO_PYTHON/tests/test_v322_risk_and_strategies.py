"""V3.2.2: gross daily loss (P0) and pre-registered hypotheses A/B/C/NO_TRADE. Synthetic only."""
import sys, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_backtest as mod  # noqa: E402
from test_core import make_bars  # noqa: E402


def cfg(**kw):
    base=dict(symbol='SYN',venue='SYNTHETIC',point_value=1,tick_size=.01,entry_spread_points=0,
              slippage_points_per_side=0,commission_per_side=0,allocation_mode='VERIFIED_COLLATERAL',
              margin_per_unit_usd=70,broker_spec_verified=True,quantity_step=1,min_quantity=1,max_quantity=1,
              max_risk_equity_fraction=0.01,buffer_ticks=0)
    base.update(kw);return mod.Config(**base)


class TestGrossDailyLoss(unittest.TestCase):
    def test_wins_do_not_replenish_daily_budget(self):
        c=cfg()
        self.assertEqual(mod.order_limits(5005,c,day_pnl=5,day_gross_loss=70)['planned_loss_cap_usd'],0)
        self.assertGreater(mod.order_limits(5005,c,day_pnl=5)['planned_loss_cap_usd'],0)  # V2 net semantics
        self.assertEqual(mod.order_limits(5005,c,day_pnl=5,day_gross_loss=35)['remaining_daily_risk_usd'],35)

    def test_engine_blocks_fourth_trade_after_loss_win_loss(self):
        f=make_bars();f['valid_session']=True;f['orb_complete']=True
        f['orb_h']=105;f['orb_l']=95;f['vwap']=160.
        for s,kind in ((10,'L'),(20,'W'),(30,'L'),(40,'L')):
            f.loc[s,['open','high','low','close']]=[100,100,65,99]
            f.loc[s+1,['open','high','low','close']]=[100,101,99,100]
            f.loc[s+2,['open','high','low','close']]=[100,101,64,70] if kind=='L' else [100,161,99,150]
        with patch.object(mod,'compute_features',return_value=f),\
             patch.object(mod,'signal_at',side_effect=lambda r: 1 if r.name in (10,20,30,40) else 0):
            res=mod.backtest(f,cfg(max_trades_per_day=4))
        self.assertEqual([round(t['net_pnl']) for t in res['trades']],[-35,60,-35])
        self.assertIn('DAY_LOSS_LIMIT',[r['reason'] for r in res['rejections']])


class TestHypotheses(unittest.TestCase):
    def row(self,**kw):
        base=dict(valid_session=True,orb_complete=True,vwap=100.,orb_h=102.,orb_l=98.,open=101.,
                  high=103.5,low=100.5,close=103.,prev_close=101.5,dev_z=np.nan,bear_recent=False,bull_recent=False)
        base.update(kw);return pd.Series(base)

    def test_A_orb_momentum_long_first_close_above_orb_high(self):
        d,stop,target=mod.plan_trade(self.row(),cfg(strategy='A_ORB_MOMENTUM'))
        self.assertEqual(d,1);self.assertEqual(stop,100.0);self.assertAlmostEqual(target,103+2*3)

    def test_A_no_signal_if_already_above(self):
        self.assertIsNone(mod.plan_trade(self.row(prev_close=102.5),cfg(strategy='A_ORB_MOMENTUM')))

    def test_C_requires_extreme_z_and_reversal_bar(self):
        c=cfg(strategy='C_VWAP_ZREVERSION')
        r=self.row(close=95.,open=94.,low=93.5,high=95.2,dev_z=-2.5)
        self.assertEqual(mod.plan_trade(r,c),(1,93.5,100.0))
        self.assertIsNone(mod.plan_trade(self.row(close=95.,open=96.,low=93.5,dev_z=-2.5),c))
        self.assertIsNone(mod.plan_trade(self.row(close=95.,open=94.,dev_z=-1.0),c))

    def test_no_trade_baseline_never_trades(self):
        self.assertIsNone(mod.plan_trade(self.row(),cfg(strategy='NO_TRADE')))

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):cfg(strategy='MARTINGALE').validate()

    def test_dev_z_is_causal(self):
        df=make_bars();rng=np.random.default_rng(3)
        df['close']=100+np.cumsum(rng.normal(0,.3,len(df)));df['high']=df.close+.5;df['low']=df.close-.5;df['open']=df.close
        c=cfg()
        a=mod.compute_features(df,c);b2=df.copy();b2.loc[60:,['open','high','low','close']]+=50
        b=mod.compute_features(b2,c)
        pd.testing.assert_series_equal(a.dev_z[:60],b.dev_z[:60])
        self.assertTrue(np.isnan(a.dev_z[:5]).all())
        self.assertTrue(np.isfinite(a.dev_z[10:]).all())

if __name__=='__main__':unittest.main()
