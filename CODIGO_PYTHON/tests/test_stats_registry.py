"""Statistics (DSR, block bootstrap, CVaR) and the pre-registration registry."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import stats_validation as sv  # noqa: E402
from research_registry import ResearchRegistry, RegistryError  # noqa: E402

SPEC={k:'x' for k in ('hypothesis','rules','symbol','timeframe','costs','primary_metric','splits','selection_criterion')}

class TestStats(unittest.TestCase):
    def test_dsr_penalises_many_trials(self):
        x=np.random.default_rng(1).normal(.08,1,300)
        self.assertGreater(sv.deflated_sharpe(x,1),sv.deflated_sharpe(x,200))
    def test_psr_half_at_benchmark_equal_sr(self):
        x=np.random.default_rng(2).normal(0,1,500);sr=sv.sharpe(x)
        self.assertAlmostEqual(sv.probabilistic_sharpe(x,sr),.5,places=6)
    def test_cvar_and_drawdown(self):
        x=np.array([-1]*5+[2]*95,float)
        self.assertEqual(sv.cvar(x,.95),-1.0);self.assertEqual(sv.max_drawdown_R([1,-1,-1,2]),-2.0)
    def test_block_bootstrap_ci_brackets_mean(self):
        x=np.random.default_rng(3).normal(.2,1,400);lo,hi=sv.block_bootstrap_mean_ci(x)
        self.assertLess(lo,x.mean());self.assertGreater(hi,x.mean())
    def test_verdicts_default_to_no_trade(self):
        self.assertEqual(sv.evaluate([],5)['verdict'],'NO_DATA_NO_TRADE')
        small=sv.evaluate(np.r_[[2.]*30,[-1.]*10],5);self.assertEqual(small['verdict'],'NO_EDGE_NO_TRADE')
        self.assertIn('INSUFFICIENT_SAMPLE',small['fails'])
        noise=sv.evaluate(np.random.default_rng(4).choice([1.5,-1.],400,p=[.4,.6]),50)
        self.assertEqual(noise['verdict'],'NO_EDGE_NO_TRADE')
    def test_strong_edge_can_become_candidate(self):
        x=np.random.default_rng(5).choice([2.,-1.],600,p=[.55,.45])
        self.assertEqual(sv.evaluate(x,4)['verdict'],'CANDIDATE_FOR_REVIEW')

class TestRegistry(unittest.TestCase):
    def setUp(self):self.t=tempfile.TemporaryDirectory();self.r=ResearchRegistry(Path(self.t.name)/'r.jsonl')
    def tearDown(self):self.t.cleanup()
    def res(self,hid='H1'):return self.r.record_result(hid,dataset_sha256='d',code_sha256='c',params={},seed=1,period={},metrics={},verdict='NO_EDGE_NO_TRADE')
    def test_result_requires_preregistration(self):
        with self.assertRaises(RegistryError):self.res()
    def test_incomplete_spec_rejected(self):
        with self.assertRaises(RegistryError):self.r.preregister('H1',{'hypothesis':'x'})
    def test_trials_counted_and_spec_immutable(self):
        self.r.preregister('H1',SPEC);self.res();self.res()
        self.assertEqual(self.r.n_trials('H1'),2)
        with self.assertRaises(RegistryError):self.r.preregister('H1',{**SPEC,'rules':'changed'})
    def test_tamper_breaks_chain(self):
        self.r.preregister('H1',SPEC);self.res()
        lines=self.r.path.read_text().splitlines();lines[1]=lines[1].replace('NO_EDGE_NO_TRADE','CANDIDATE_FOR_REVIEW')
        self.r.path.write_text('\n'.join(lines)+'\n')
        with self.assertRaises(RegistryError):self.r.verify()
    def test_rejected_strategies_kept(self):
        self.r.preregister('H1',SPEC);self.r.reject('H1','DSR<0.95','D03')
        self.assertEqual([e['kind'] for e in self.r.entries()],['PREREGISTER','REJECT'])

class TestRunner(unittest.TestCase):
    def test_runner_on_synthetic_never_declares_winner_and_keeps_holdout_sealed(self):
        from test_walk_forward import synthetic
        import research_runner as rr
        df,_=synthetic(days=60,seed=11)
        d=df[['timestamp','open','high','low','close','volume']].copy();d['spread']=.3
        d['timestamp']=d.timestamp.dt.strftime('%Y-%m-%dT%H:%M:%S+00:00')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'b.csv';d.to_csv(p,index=False)
            cfgp=Path(__file__).resolve().parents[1]/'config_xauusd_dukascopy.json'
            rep=rr.run(p,cfgp,Path(t)/'o','2026-01-31','2026-03-15',open_holdout=True)
            self.assertNotEqual(rep['overall'],'CANDIDATE_FOR_REVIEW')
            self.assertEqual(rep['holdout'],'NO_CANDIDATES_HOLDOUT_KEPT_SEALED')
            self.assertEqual(len(rep['ranking']),6)
            reg=ResearchRegistry(Path(t)/'o'/'research_registry.jsonl');self.assertTrue(reg.verify())
            self.assertEqual(reg.n_trials(),6)

if __name__=='__main__':unittest.main()
