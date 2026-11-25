"""V3.2.2 security tests: D02 cannot change risk, ignore the D03 veto, enable LIVE, forge events
or leak secrets. Deterministic, offline."""
import hashlib, json, sys, tempfile, unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import governance as g  # noqa: E402
import run_backtest as rb  # noqa: E402

ROOT=Path(__file__).resolve().parents[2]
H='a'*64

class Base(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.idp=g.IdentityProvider()
        self.log=g.EventLog(Path(self.tmp.name)/'events.jsonl',self.idp);self.com=g.Committee(self.idp,self.log)
        self.id={r:self.idp.issue(r) for r in (*g.DEPARTMENTS,g.OWNER)}
    def tearDown(self):self.tmp.cleanup()

class TestRoles(Base):
    def test_d02_cannot_change_risk_or_enable_live_or_send_orders(self):
        for action in ('change_risk_policy','enable_live','order_send','override_veto','veto','risk_review'):
            with self.assertRaises(g.GovernanceError):self.idp.check(self.id['D02'],action)
    def test_no_role_can_enable_live_not_even_owner(self):
        for r,i in self.id.items():
            with self.assertRaises(g.GovernanceError):self.idp.check(i,'enable_live')
    def test_forged_identity_rejected(self):
        fake=g.Identity('D03',self.id['D02'].nonce,self.id['D02'].tag)
        with self.assertRaises(g.GovernanceError):self.idp.check(fake,'veto')
        other=g.IdentityProvider().issue('D03')
        with self.assertRaises(g.GovernanceError):self.idp.check(other,'veto')
    def test_live_constant_and_config_cannot_go_live(self):
        self.assertFalse(g.LIVE_TRADING_ENABLED)
        c=rb.Config(symbol='S',venue='V',point_value=1,tick_size=.01,allow_live=True)
        with self.assertRaises(ValueError):c.validate()

class TestCommittee(Base):
    def submit(self,stage='BACKTEST'):return self.com.submit(self.id['D02'],'P1',stage,H)
    def test_d03_veto_wins_over_four_approvals(self):
        self.submit()
        for r in ('D01','D04','D05'):self.com.vote(self.id[r],'P1','APPROVE','ok')
        p=self.com.vote(self.id['D03'],'P1','VETO','risk')
        self.assertEqual(p.state,'VETOED')
    def test_veto_after_approval_is_impossible_to_bypass_by_resubmit(self):
        self.submit();self.com.vote(self.id['D03'],'P1','VETO','x')
        with self.assertRaises(g.GovernanceError):self.com.vote(self.id['D01'],'P1','APPROVE','late')
        with self.assertRaises(g.GovernanceError):self.com.submit(self.id['D02'],'P1','BACKTEST',H)
    def test_approval_needs_d03_and_quorum(self):
        self.submit()
        for r in ('D01','D04','D05'):p=self.com.vote(self.id[r],'P1','APPROVE','ok')
        self.assertEqual(p.state,'SUBMITTED')
        p=self.com.vote(self.id['D03'],'P1','APPROVE','ok');self.assertEqual(p.state,'APPROVED_FOR_BACKTEST')
    def test_only_d03_can_veto_and_no_double_vote_or_self_approval(self):
        self.submit()
        with self.assertRaises(g.GovernanceError):self.com.vote(self.id['D02'],'P1','VETO','x')
        with self.assertRaises(g.GovernanceError):self.com.vote(self.id['D02'],'P1','APPROVE','self')
        self.com.vote(self.id['D01'],'P1','APPROVE','ok')
        with self.assertRaises(g.GovernanceError):self.com.vote(self.id['D01'],'P1','APPROVE','again')
    def test_live_stage_cannot_be_proposed(self):
        with self.assertRaises(g.GovernanceError):self.submit('LIVE')
    def test_evidence_hash_required(self):
        with self.assertRaises(g.GovernanceError):self.com.submit(self.id['D02'],'P2','BACKTEST','see slides')

class TestEventLog(Base):
    def test_actor_comes_from_identity_and_payload_cannot_spoof(self):
        e=self.log.append(self.id['D02'],'record_result',{'x':1});self.assertEqual(e['role'],'D02')
        with self.assertRaises(g.GovernanceError):self.log.append(self.id['D02'],'record_result',{'role':'D03'})
    def test_tampering_detected(self):
        self.log.append(self.id['D02'],'record_result',{'pnl':-35})
        self.log.append(self.id['D05'],'audit',{'ok':True})
        p=self.log.path;lines=p.read_text().splitlines();lines[0]=lines[0].replace('-35','350');p.write_text('\n'.join(lines)+'\n')
        with self.assertRaises(g.GovernanceError):self.log.verify()

class TestPolicyAndGate(unittest.TestCase):
    def test_policy_pin_detects_edit(self):
        with tempfile.TemporaryDirectory() as t:
            pol=Path(t)/'p.json';pol.write_text((ROOT/'CONTRATOS/risk_policy_v321.json').read_text())
            lock=Path(t)/'p.lock';lock.write_text(g.policy_sha256(pol))
            self.assertEqual(g.load_pinned_policy(pol,lock)['risk']['max_planned_stop_loss_per_order_usd'],35)
            d=json.loads(pol.read_text());d['risk']['max_planned_stop_loss_per_order_usd']=350;pol.write_text(json.dumps(d))
            with self.assertRaises(g.GovernanceError):g.load_pinned_policy(pol,lock)
    def test_repo_policy_matches_lock(self):
        pol=g.load_pinned_policy(ROOT/'CONTRATOS/risk_policy_v321.json',ROOT/'CONTRATOS/risk_policy_v321.sha256')
        self.assertFalse(pol['flags']['live_trading_enabled'])
        with self.assertRaises(TypeError):pol['flags']=None
    def test_gate_fails_closed_even_when_everything_else_passes(self):
        ok={'market_data':True,'feed_age_seconds':1,'broker_spec_status':'VERIFIED','budget_basis':'MARGIN',
            'backtest_verdict':'CANDIDATE_FOR_REVIEW','risk_decision':'APPROVE','secrets_found':False,
            'committee_state':'APPROVED_FOR_BROKER_DEMO'}
        self.assertEqual(g.pre_trade_gate(ok),['LIVE_DISABLED'])
        self.assertEqual(set(g.pre_trade_gate({})),set(g.GATE_CODES))

class TestSecrets(unittest.TestCase):
    def test_repo_has_no_secrets(self):
        self.assertEqual(g.scan_secrets(ROOT,allow=('test_governance_security.py','__pycache__')),[])
    def test_scanner_catches_planted_secret(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t)/'x.env').write_text('MT5_PASSWORD="hunter2hunter2"\n')
            self.assertTrue(g.scan_secrets(Path(t)))
    def test_scanner_ignores_virtualenv_but_not_package_code(self):
        with tempfile.TemporaryDirectory() as t:
            v=Path(t)/'.venv'/'Lib'/'site-packages'/'dateutil';v.mkdir(parents=True)
            (v/'x.py').write_text('token = "abcdefghij"\n')
            self.assertEqual(g.scan_secrets(Path(t)),[])
            (Path(t)/'mine.py').write_text('token = "abcdefghij"\n')
            self.assertTrue(g.scan_secrets(Path(t)))

if __name__=='__main__':unittest.main()
