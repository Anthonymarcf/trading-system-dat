"""Regression tests for defects found in the V2 audit (2026-11-15). Synthetic data only."""
import importlib.util, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd

CODE=Path(__file__).resolve().parents[1]/'run_backtest.py'
spec=importlib.util.spec_from_file_location('run_backtest',CODE)
mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
from test_core import make_bars  # noqa: E402


def engine_frame():
    f=make_bars();f['valid_session']=True;f['orb_complete']=True
    f['orb_h']=105;f['orb_l']=95;f['vwap']=120.
    f.loc[10,'low']=97;f.loc[10,'close']=99
    return f


def run(f,cfg,signal_row=10):
    with patch.object(mod,'compute_features',return_value=f),\
         patch.object(mod,'signal_at',side_effect=lambda row: 1 if row.name==signal_row else 0):
        return mod.backtest(f,cfg)


def collateral_cfg(**kw):
    base=dict(symbol='SYN',venue='SYNTHETIC',point_value=1,tick_size=.01,entry_spread_points=0,
              slippage_points_per_side=0,commission_per_side=0,allocation_mode='VERIFIED_COLLATERAL',
              margin_per_unit_usd=70,broker_spec_verified=True,quantity_step=1,min_quantity=1,max_quantity=1)
    base.update(kw);return mod.Config(**base)


class TestV3Fixes(unittest.TestCase):
    def test_entry_open_through_stop_is_rejected_not_traded(self):
        f=engine_frame();f.loc[11,['open','high','low','close']]=[90,92,88,91]
        res=run(f,collateral_cfg())
        self.assertEqual(res['trades'],[])
        self.assertIn('ENTRY_OPEN_THROUGH_STOP',[r['reason'] for r in res['rejections']])

    def test_timestamp_offset_must_end_string(self):
        cfg=collateral_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'b.csv'
            # '-1112' inside the date satisfied the unanchored V2 regex
            p.write_text('timestamp,open,high,low,close,volume\n2026-1112 09:30,100,101,99,100,5\n')
            with self.assertRaises(ValueError):mod.read_bars(p,cfg)
            p.write_text('timestamp,open,high,low,close,volume\n2026-11-12T14:30:00+00:00,100,101,99,100,5\n')
            self.assertEqual(len(mod.read_bars(p,cfg)),1)

    def test_observed_spread_column_is_used_for_fills(self):
        f=engine_frame();f['spread']=0.0
        f.loc[11,['open','high','low','close']]=[100,101,99,100];f.loc[11,'spread']=0.4
        f.loc[12,['open','high','low','close']]=[100,121,99.5,120];f.loc[12,'spread']=1.0
        res=run(f,collateral_cfg())
        t=res['trades'][0]
        self.assertAlmostEqual(t['entry'],100.2)       # ask = mid + 0.4/2
        self.assertEqual(t['exit_reason'],'TARGET')
        self.assertAlmostEqual(t['exit'],119.5)        # bid at exit bar = 120 - 1.0/2
        self.assertAlmostEqual(t['net_pnl'],19.3)

    def test_negative_or_nan_spread_rejected_on_read(self):
        cfg=collateral_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'b.csv'
            p.write_text('timestamp,open,high,low,close,volume,spread\n2026-11-12T14:30:00Z,100,101,99,100,5,-0.1\n')
            with self.assertRaises(ValueError):mod.read_bars(p,cfg)

    def test_pct_notional_costs_reduce_pnl_and_count_in_planned_loss(self):
        f=engine_frame();f.loc[11,['open','high','low','close']]=[100,101,99,100]
        f.loc[12,['open','high','low','close']]=[100,121,99.5,120]
        res=run(f,collateral_cfg(cost_pct_notional_per_side=0.005))
        t=res['trades'][0]
        self.assertAlmostEqual(t['planned_loss_usd'],3.01+2*0.005*100)
        self.assertAlmostEqual(t['net_pnl'],20-0.005*(100+120))

    def test_session_end_exit_is_labelled(self):
        f=engine_frame();f.loc[70,'low']=97;f.loc[70,'close']=99
        cfg=collateral_cfg(max_hold_bars=50)
        res=run(f,cfg,signal_row=70)
        self.assertEqual(res['trades'][0]['exit_reason'],'SESSION_END')

    def test_validate_rejects_negative_pct_cost(self):
        with self.assertRaises(ValueError):collateral_cfg(cost_pct_notional_per_side=-0.01).validate()

if __name__=='__main__':unittest.main()
