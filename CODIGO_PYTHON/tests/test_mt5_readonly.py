"""MT5 adapter must be read-only and off by default. Uses a fake terminal module."""
import sys, unittest
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mt5_readonly as m  # noqa: E402

class FakeMT5:
    def __init__(self):self.sent=[];self.init_kwargs=None
    def initialize(self,**k):self.init_kwargs=k;return True
    def account_info(self):return NS(currency='USD',balance=5000.,equity=5000.,margin_free=5000.,leverage=100,trade_mode=0,login=123456,name='X')
    def symbol_info(self,s):return NS(trade_contract_size=100.,volume_min=.01,volume_max=50.,volume_step=.01,trade_tick_size=.01,trade_tick_value=1.,trade_stops_level=10,trade_freeze_level=0,currency_profit='USD',currency_margin='USD',spread=25)
    def symbol_info_tick(self,s):return NS(time=1000.,bid=3999.8,ask=4000.1)
    def positions_get(self):return []
    def order_send(self,req):self.sent.append(req);return 'SENT'

ON={'MT5_READONLY_ENABLED':'1'}

class TestMT5ReadOnly(unittest.TestCase):
    def test_disabled_by_default(self):
        with self.assertRaises(PermissionError):m.MT5ReadOnly(FakeMT5(),env={})
    def test_order_send_unreachable(self):
        f=FakeMT5();a=m.MT5ReadOnly(f,env=ON)
        for name in ('order_send','order_check','order_calc_margin','orderSend'):
            with self.assertRaises(PermissionError):getattr(a,name)
        with self.assertRaises(PermissionError):a._call('order_send',{})
        self.assertEqual(f.sent,[])
    def test_reads_spec_and_omits_identity(self):
        a=m.MT5ReadOnly(FakeMT5(),env=ON);self.assertEqual(a.connect(),'READ_ONLY_READY')
        acc=a.account();self.assertNotIn('login',acc);self.assertNotIn('name',acc)
        s=a.symbol_spec('GOLD.m');self.assertEqual(s['semantic_symbol'],'XAUUSD');self.assertEqual(s['contract_size'],100.)
        self.assertEqual(s['status'],'READ_FROM_TERMINAL_NOT_VERIFIED')
    def test_stale_feed_detected(self):
        a=m.MT5ReadOnly(FakeMT5(),env=ON,clock=lambda:1003.);self.assertEqual(a.feed_status('XAUUSD')['state'],'READ_ONLY_READY')
        a=m.MT5ReadOnly(FakeMT5(),env=ON,clock=lambda:1010.);self.assertEqual(a.feed_status('XAUUSD')['state'],'STALE')
    def test_credentials_only_from_env_and_not_in_repr(self):
        f=FakeMT5();env={**ON,'MT5_LOGIN':'5550001','MT5_SERVER':'Demo-1','MT5_PASSWORD':'pw-from-env'}
        a=m.MT5ReadOnly(f,env=env);a.connect()
        self.assertEqual(f.init_kwargs['login'],5550001);self.assertNotIn('pw-from-env',repr(a))
    def test_symbol_normalization(self):
        for s,exp in (('US100','NAS100'),('USTEC.pro','NAS100'),('NAS100m','NAS100'),('XAUUSD.raw','XAUUSD'),('EURUSD',None)):
            self.assertEqual(m.normalize_symbol(s),exp,s)

if __name__=='__main__':unittest.main()
