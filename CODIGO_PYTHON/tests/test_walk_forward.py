"""Walk-forward leakage tests. Synthetic random-walk bars only; results are NOT market evidence."""
import importlib.util, sys, unittest
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_backtest as rb  # noqa: E402
import walk_forward as wf  # noqa: E402


def synthetic(start='2026-01-05',days=90,seed=1):
    rng=np.random.default_rng(seed);rows=[];p=100.
    for d in pd.bdate_range(start,periods=days):
        ts=pd.date_range(f'{d.date()} 09:30',periods=78,freq='5min',tz='America/New_York')
        for t in ts:
            o=p;c=max(1,o+rng.normal(0,.4));h=max(o,c)+abs(rng.normal(0,.3));l=min(o,c)-abs(rng.normal(0,.3))
            rows.append((t,o,h,l,c,float(rng.integers(1,100))));p=c
    df=pd.DataFrame(rows,columns=['timestamp','open','high','low','close','volume'])
    df['timestamp']=df.timestamp.dt.tz_convert('UTC')
    cfg=rb.Config(symbol='SYN',venue='SYN',point_value=1,tick_size=.01,quantity_step=.001,min_quantity=.001)
    df['local']=df.timestamp.dt.tz_convert(cfg.timezone)
    df['date']=df.local.dt.strftime('%Y-%m-%d');df['clock']=df.local.dt.strftime('%H:%M')
    return df,cfg

GRID={'fvg_age_bars':[6,24]}

class TestWalkForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df,cls.cfg=synthetic()

    def test_folds_are_ordered_and_embargoed(self):
        folds=wf.make_folds(self.df.date.tolist(),2,1,embargo_days=1)
        self.assertGreaterEqual(len(folds),2)
        for f in folds:
            self.assertLess(f['train_end'],f['test_start'])
            gap=(pd.Timestamp(f['test_start'])-pd.Timestamp(f['train_end'])).days
            self.assertGreaterEqual(gap,2)

    def test_selection_ignores_future_data(self):
        f0=wf.make_folds(self.df.date.tolist(),2,1)[0]
        tr=wf._slice(self.df,f0['train_start'],f0['train_end'])
        a,_=wf.select_on_train(tr,self.cfg,GRID,min_trades=1)
        mutated=self.df.copy();m=mutated.date>f0['train_end']
        mutated.loc[m,['open','high','low','close']]*=3.0
        tr2=wf._slice(mutated,f0['train_start'],f0['train_end'])
        b,_=wf.select_on_train(tr2,self.cfg,GRID,min_trades=1)
        self.assertEqual(a.fvg_age_bars,b.fvg_age_bars)

    def test_grid_cannot_lower_policy_rr(self):
        with self.assertRaises(ValueError):wf.grid_configs(self.cfg,{'min_net_rr':[1.0]})

    def test_insufficient_train_trades_keeps_baseline(self):
        f0=wf.make_folds(self.df.date.tolist(),2,1)[0]
        tr=wf._slice(self.df,f0['train_start'],f0['train_end'])
        c,_=wf.select_on_train(tr,self.cfg,GRID,min_trades=10**6)
        self.assertIs(c,self.cfg)

    def test_report_runs_end_to_end_and_baseline_present(self):
        rep=wf.walk_forward(self.df,self.cfg,2,1,grid=GRID,min_trades=1)
        self.assertEqual(rep['errors'],[])
        self.assertIn('oos_baseline',rep);self.assertIn('oos_selected',rep)
        for t in rep['oos_trades_selected']:
            fo=rep['folds'][t['fold']]
            self.assertGreaterEqual(t['signal_timestamp'][:10],fo['test_start'])

if __name__=='__main__':unittest.main()
