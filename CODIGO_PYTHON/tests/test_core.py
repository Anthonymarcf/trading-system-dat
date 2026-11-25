import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd

CODE=Path(__file__).resolve().parents[1]/'run_backtest.py'
spec=importlib.util.spec_from_file_location('run_backtest',CODE)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)


def make_bars(start='2026-11-12 09:30',count=78):
    ts=pd.date_range(start,periods=count,freq='5min',tz='America/New_York')
    df=pd.DataFrame({'timestamp':ts,'open':[100.]*count,'high':[101.]*count,
        'low':[99.]*count,'close':[100.]*count,'volume':[1.]*count})
    df['local']=df.timestamp.dt.tz_convert('America/New_York')
    df['date']=df.local.dt.strftime('%Y-%m-%d')
    df['clock']=df.local.dt.strftime('%H:%M')
    return df

class TestCapitalAndSafety(unittest.TestCase):
    def setUp(self):
        self.cfg=mod.Config(symbol='XAUUSD_RESEARCH',venue='TEST',point_value=1,tick_size=.01,
                            quantity_step=.001,min_quantity=.001,max_quantity=1000)
        self.cfg.validate()

    def test_base_70_is_allocation_not_risk(self):
        caps=mod.order_limits(5000,self.cfg)
        self.assertEqual(caps['budget_usd'],70)
        self.assertEqual(caps['planned_loss_cap_usd'],35)
        self.assertEqual(caps['daily_loss_ceiling_usd'],70)

    def test_compounding_is_stepwise_and_reversible(self):
        self.assertEqual(mod.order_budget(5499,self.cfg),70)
        self.assertEqual(mod.order_budget(5500,self.cfg),75)
        self.assertEqual(mod.order_budget(6000,self.cfg),80)
        self.assertEqual(mod.order_budget(5500,self.cfg),75) # after drawdown
        self.assertEqual(mod.order_budget(1000000,self.cfg),140)

    def test_notional_budget_limits_fractional_spot(self):
        q=mod.position_size(5000,35,4000,self.cfg)
        self.assertAlmostEqual(q,.017)
        self.assertLessEqual(q*4000,70)
        self.assertLessEqual(q*35,35)
        self.assertLessEqual(q*35,q*4000*.5)

    def test_notional_budget_rejects_mnq_whole_contract(self):
        cfg=mod.Config(symbol='MNQ',venue='CME',point_value=2,tick_size=.25,
                       quantity_step=1,min_quantity=1,max_quantity=2)
        cfg.validate()
        self.assertEqual(mod.position_size(5000,25,28000,cfg),0)

    def test_margin_requires_verified_contract(self):
        self.cfg.allocation_mode='VERIFIED_COLLATERAL'
        with self.assertRaises(ValueError):self.cfg.validate()
        self.cfg.margin_per_unit_usd=70
        with self.assertRaises(ValueError):self.cfg.validate()
        self.cfg.broker_spec_verified=True
        self.cfg.validate()
        self.assertAlmostEqual(mod.position_size(5000,35,4000,self.cfg),1.0)
        self.assertEqual(mod.position_size(5000,36,4000,self.cfg),0)

    def test_daily_loss_and_risk_remaining(self):
        self.assertAlmostEqual(mod.order_limits(4965,self.cfg,-35)['planned_loss_cap_usd'],34.755)
        self.assertEqual(mod.order_limits(4930,self.cfg,-70)['planned_loss_cap_usd'],0)

    def test_stop_limit_must_include_costs(self):
        self.cfg.allocation_mode='VERIFIED_COLLATERAL'
        self.cfg.broker_spec_verified=True
        self.cfg.margin_per_unit_usd=70
        self.assertEqual(mod.position_size(5000,35.01,4000,self.cfg),0)

    def test_no_live_and_mode_validation(self):
        self.cfg.allow_live=True
        with self.assertRaises(ValueError):self.cfg.validate()
        self.cfg.allow_live=False
        self.cfg.mode='LIVE'
        with self.assertRaises(ValueError):self.cfg.validate()

    def test_gap_stop_executes_at_open(self):
        e,p=mod.exit_fill_price(open_price=90,high=94,low=88,stop=97.85,
                                target=105,direction=1,adverse_half_spread_slippage=.2)
        self.assertEqual(e,'STOP_GAP')
        self.assertAlmostEqual(p,89.8)
        # Cannot claim $35 stop loss when adverse open realizes a greater loss.
        e,p=mod.exit_fill_price(open_price=120,high=125,low=118,stop=110,
                                target=90,direction=-1,adverse_half_spread_slippage=.2)
        self.assertEqual(e,'STOP_GAP')
        self.assertAlmostEqual(p,120.2)

    def test_same_bar_both_barriers_is_stop_first(self):
        self.assertEqual(mod.barrier_event(110,90,95,105,1),'STOP')
        self.assertEqual(mod.barrier_event(110,90,105,95,-1),'STOP')

    def test_vwap_causal_and_after_orb(self):
        df=make_bars()
        base=mod.compute_features(df,self.cfg)
        altered=df.copy();altered.loc[77,'high']=999;altered.loc[77,'close']=800
        modif=mod.compute_features(altered,self.cfg)
        self.assertEqual(base.loc[10,'vwap'],modif.loc[10,'vwap'])
        self.assertFalse(base.loc[5,'orb_complete'])
        self.assertTrue(base.loc[6,'orb_complete'])
        self.assertTrue(base.valid_session.all())

    def test_missing_any_post_orb_bar_rejects_day(self):
        d=make_bars().drop(index=35).reset_index(drop=True)
        res=mod.compute_features(d,self.cfg)
        self.assertFalse(res.valid_session.any())

    def test_only_opening_range_bars_is_not_full_session(self):
        d=make_bars(count=6)
        res=mod.compute_features(d,self.cfg)
        self.assertFalse(res.valid_session.any())

    def test_input_requires_timezone_and_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bars.csv'
            p.write_text('timestamp,open,high,low,close,volume\n2026-11-12 09:30,100,101,99,100,5\n')
            with self.assertRaises(ValueError):mod.read_bars(p,self.cfg)

    def test_no_fake_win_rate_without_trades(self):
        x=mod.calculate_metrics([],{'2026-11-12':0.0},self.cfg)
        self.assertIsNone(x['win_rate'])
        self.assertEqual(x['trades'],0)

    def test_backtest_records_actual_gap_loss_even_if_exceeding_plan(self):
        cfg=mod.Config(symbol='DEMO_VERIFIED_COLLATERAL',venue='SYNTHETIC',point_value=1,
                tick_size=.01,entry_spread_points=0,slippage_points_per_side=0,
                commission_per_side=0,allocation_mode='VERIFIED_COLLATERAL',
                margin_per_unit_usd=70,broker_spec_verified=True,
                quantity_step=1,min_quantity=1,max_quantity=1,min_net_rr=1.5)
        f=make_bars();f['valid_session']=True;f['orb_complete']=True
        f['orb_h']=105;f['orb_l']=95;f['vwap']=120.
        f.loc[10,'low']=97; f.loc[10,'close']=99
        f.loc[11,['open','high','low','close']]=[100,101,99,100]
        f.loc[12,['open','high','low','close']]=[50,60,45,55]
        # Bypass actual signal features only to test ORDER/FILL engine end-to-end.
        with patch.object(mod,'compute_features',return_value=f),\
             patch.object(mod,'signal_at',side_effect=lambda row: 1 if row.name==10 else 0):
            result=mod.backtest(f,cfg)
        self.assertEqual(len(result['trades']),1)
        t=result['trades'][0]
        self.assertEqual(t['exit_reason'],'STOP_GAP')
        self.assertAlmostEqual(t['entry'],100)
        self.assertAlmostEqual(t['stop'],96.99)
        self.assertAlmostEqual(t['planned_loss_usd'],3.01)
        self.assertAlmostEqual(t['net_pnl'],-50)
        self.assertLess(t['net_pnl'],-t['planned_loss_usd'])

if __name__=='__main__':unittest.main()
