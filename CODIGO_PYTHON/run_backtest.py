#!/usr/bin/env python3
"""BAR-ONLY intraday research simulator v2. No APIs, trading accounts or live orders.

Timestamps are timezone-aware bar START times. At most 1 open position.
A signal uses completed bar t; earliest entry is next bar's OPEN (t+1).
Gaps through stop execute at observed adverse OPEN, not ideal stop.
OHLC alone cannot guarantee real fills, particularly on leveraged products.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

EPS=1e-9
STRATEGIES=('B_SWEEP_FVG_VWAP','A_ORB_MOMENTUM','C_VWAP_ZREVERSION','D_INTRADAY_MOMENTUM',
            'E_SQUEEZE_BREAKOUT','NO_TRADE')

@dataclass
class Config:
    symbol: str
    venue: str
    point_value: float
    tick_size: float
    timezone: str = 'America/New_York'
    session_start: str = '09:30'
    orb_minutes: int = 30
    session_end: str = '16:00'
    bar_minutes: int = 5
    min_gap_points: float = 0.0
    fvg_age_bars: int = 12
    entry_spread_points: float = 0.5
    slippage_points_per_side: float = 0.25
    commission_per_side: float = 0.0
    # Costs proportional to notional per side (e.g. broker FX conversion 0.005 = 0.5%).
    cost_pct_notional_per_side: float = 0.0
    buffer_ticks: int = 1
    initial_equity: float = 5000.0
    order_budget_usd: float = 70.0
    stop_budget_fraction: float = 0.50
    max_risk_equity_fraction: float = 0.007
    daily_loss_fraction: float = 0.014
    budget_profit_step_usd: float = 500.0
    budget_increase_step_usd: float = 5.0
    budget_ceiling_usd: float = 140.0
    quantity_step: float = 0.01
    min_quantity: float = 0.01
    max_quantity: float = 100000.0
    # NOTIONAL: capital deployed is position market value (no leverage).
    # VERIFIED_COLLATERAL: capital deployed is broker margin for the specific contract.
    allocation_mode: str = 'NOTIONAL'
    margin_per_unit_usd: Optional[float] = None
    broker_spec_verified: bool = False
    max_notional_fraction_of_equity: float = 1.0
    max_trades_per_day: int = 2
    max_hold_bars: int = 18
    min_net_rr: float = 1.5
    # Pre-registered hypothesis (V3.2.2): B = original sweep+FVG->VWAP; A = ORB momentum;
    # C = VWAP z-score reversion; NO_TRADE = abstention baseline.
    strategy: str = 'B_SWEEP_FVG_VWAP'
    a_target_r: float = 2.0
    c_entry_z: float = 2.0
    # D = intraday momentum (first-30-min return predicts the last 30 min, cf. P13 in the library);
    # E = volatility-squeeze breakout of the last e_lookback bars. Not ICT, not VWAP reversion.
    d_target_r: float = 2.0
    e_lookback: int = 12
    e_squeeze: float = 0.6
    e_target_r: float = 2.0
    # LEVEL: an intrabar stop fills at the stop level (+slippage). BAR_EXTREME: stress test, it fills at the
    # bar low/high instead (worst price traded in that bar). Bars cannot show how far price jumped past
    # the stop, and a null test on random walks showed LEVEL is optimistic for tight stops.
    stop_fill_mode: str = 'LEVEL'
    seed: int = 42
    mode: str = 'RESEARCH_ONLY'
    allow_live: bool = False

    def validate(self):
        if self.allow_live or self.mode not in ('RESEARCH_ONLY','PAPER_SIM'):
            raise ValueError('Live execution forbidden in this package')
        for k in ('point_value','tick_size','initial_equity','order_budget_usd','bar_minutes',
                  'orb_minutes','max_quantity','min_quantity','quantity_step','max_hold_bars',
                  'max_trades_per_day','budget_profit_step_usd','budget_ceiling_usd'):
            if not (math.isfinite(getattr(self,k)) and getattr(self,k)>0):
                raise ValueError(f'{k} must be finite and positive')
        for k in ('entry_spread_points','slippage_points_per_side','commission_per_side',
                  'min_gap_points','buffer_ticks','budget_increase_step_usd',
                  'cost_pct_notional_per_side'):
            if not (math.isfinite(getattr(self,k)) and getattr(self,k)>=0):
                raise ValueError(f'{k} must be finite and >=0')
        if not (0<self.stop_budget_fraction<=.5):
            raise ValueError('Stop may consume no more than 50% of allocated order capital')
        if not (0<self.max_risk_equity_fraction<self.daily_loss_fraction<1):
            raise ValueError('Invalid equity risk/daily loss fractions')
        if not (0<self.max_notional_fraction_of_equity<=1):
            raise ValueError('Maximum notional fraction must be in (0,1]')
        if self.budget_ceiling_usd<self.order_budget_usd:
            raise ValueError('Budget ceiling below starting budget')
        if self.min_quantity>self.max_quantity:
            raise ValueError('min_quantity > max_quantity')
        for k in ('quantity_step','min_quantity','max_quantity'):
            if not math.isclose(getattr(self,k)/self.quantity_step,round(getattr(self,k)/self.quantity_step),abs_tol=1e-6):
                raise ValueError(f'{k} must be a multiple of quantity_step')
        if self.allocation_mode not in ('NOTIONAL','VERIFIED_COLLATERAL'):
            raise ValueError('Unknown capital allocation mode')
        if self.allocation_mode=='VERIFIED_COLLATERAL':
            if not self.broker_spec_verified or self.margin_per_unit_usd is None or self.margin_per_unit_usd<=0:
                raise ValueError('Broker/contract margin specifications must be independently verified')
        if self.orb_minutes % self.bar_minutes:
            raise ValueError('ORB must cover exact integer number of bars')
        start=datetime.strptime(self.session_start,'%H:%M')
        end=datetime.strptime(self.session_end,'%H:%M')
        if not end>start or (end-start).total_seconds()/60%self.bar_minutes:
            raise ValueError('Only continuous same-day sessions supported, divisible by bar_minutes')
        if (end-start).total_seconds()/60<=self.orb_minutes:
            raise ValueError('Trading session too short')
        if self.min_net_rr<=0:
            raise ValueError('min_net_rr must be positive')
        if self.strategy not in STRATEGIES:
            raise ValueError(f'Unknown strategy {self.strategy}')
        if not (self.a_target_r>0 and self.c_entry_z>0 and self.d_target_r>0 and self.e_target_r>0 and self.e_squeeze>0):
            raise ValueError('strategy parameters must be positive')
        if int(self.e_lookback)!=self.e_lookback or self.e_lookback<2:
            raise ValueError('e_lookback must be an integer >= 2')
        if self.stop_fill_mode not in ('LEVEL','BAR_EXTREME'):
            raise ValueError('stop_fill_mode must be LEVEL or BAR_EXTREME')
        ZoneInfo(self.timezone)


def read_bars(path:Path,cfg:Config)->pd.DataFrame:
    df=pd.read_csv(path)
    expected={'timestamp','open','high','low','close','volume'}
    if not expected.issubset(df.columns):
        raise ValueError('CSV requires timestamp,open,high,low,close,volume')
    if df.empty: raise ValueError('Empty dataset')
    # Anchored: offset must END the timestamp (v2 regex was unanchored and could match date parts).
    if not df.timestamp.astype(str).str.strip().str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$',regex=True).all():
        raise ValueError('All timestamps must contain explicit timezone offset/Z')
    df['timestamp']=pd.to_datetime(df.timestamp,utc=True,errors='raise')
    if df.timestamp.isna().any() or df.timestamp.duplicated().any() or not df.timestamp.is_monotonic_increasing:
        raise ValueError('Timestamps must be increasing, non-null and unique')
    for c in ('open','high','low','close','volume'):
        df[c]=pd.to_numeric(df[c],errors='raise')
        if not np.isfinite(df[c]).all():raise ValueError(f'Non-finite {c}')
    if (df[['open','high','low','close']]<=0).any().any():
        raise ValueError('Nonpositive price')
    if ((df.high<df[['open','close','low']].max(axis=1)) |
        (df.low>df[['open','close','high']].min(axis=1)) | (df.volume<0)).any():
        raise ValueError('Invalid OHLCV')
    if 'spread' in df.columns:
        # Observed bid/ask spread at bar open, in price points (from a bid/ask importer).
        df['spread']=pd.to_numeric(df['spread'],errors='raise')
        if not np.isfinite(df['spread']).all() or (df['spread']<0).any():
            raise ValueError('spread column must be finite and >=0 (crossed quotes rejected upstream)')
    df['local']=df.timestamp.dt.tz_convert(cfg.timezone)
    df['date']=df.local.dt.strftime('%Y-%m-%d')
    df['clock']=df.local.dt.strftime('%H:%M')
    return df.reset_index(drop=True)


def clock_plus(s:str,minutes:int)->str:
    return (datetime.strptime(s,'%H:%M')+timedelta(minutes=minutes)).strftime('%H:%M')


def compute_features(df:pd.DataFrame,cfg:Config)->pd.DataFrame:
    """Per-session causal features. v3: same semantics as v2, vectorised per day with numpy."""
    out=df.copy()
    n=len(out)
    vwap=np.full(n,np.nan);orb_h=np.full(n,np.nan);orb_l=np.full(n,np.nan)
    orb_complete=np.zeros(n,bool);bull_fvg=np.zeros(n,bool);bear_fvg=np.zeros(n,bool)
    bull_recent=np.zeros(n,bool);bear_recent=np.zeros(n,bool);valid=np.zeros(n,bool)
    prev_close=np.full(n,np.nan);dev_z=np.full(n,np.nan)
    sess_idx=np.full(n,-1);orb_ret=np.full(n,np.nan);hh=np.full(n,np.nan);ll=np.full(n,np.nan)
    lb=int(cfg.e_lookback)
    required_orb=cfg.orb_minutes//cfg.bar_minutes
    session_minutes=(datetime.strptime(cfg.session_end,'%H:%M')-datetime.strptime(cfg.session_start,'%H:%M')).seconds//60
    required_bars=session_minutes//cfg.bar_minutes
    clocks_expected=[clock_plus(cfg.session_start,i*cfg.bar_minutes) for i in range(required_bars)]
    clock=out['clock'].to_numpy();H=out['high'].to_numpy(float);L=out['low'].to_numpy(float)
    C=out['close'].to_numpy(float);V=out['volume'].to_numpy(float);TS=out['timestamp']
    in_sess=(clock>=cfg.session_start)&(clock<cfg.session_end)
    step=pd.Timedelta(minutes=cfg.bar_minutes)
    for day,idxs in out.groupby('date',sort=False).indices.items():
        sess=np.asarray(idxs)[in_sess[idxs]]
        # Reject incomplete days, including internal gaps, missing open, missing close,
        # and data consisting only of the opening range. We do not forward-fill.
        if len(sess)!=required_bars or list(clock[sess])!=clocks_expected:
            continue
        if not (TS.iloc[sess].diff().dropna()==step).all():
            continue
        h=H[sess];l=L[sess];c=C[sess];v=V[sess]
        cumv=np.cumsum(v);cumpv=np.cumsum((h+l+c)/3.*v)
        with np.errstate(invalid='ignore',divide='ignore'):
            vw=np.where(cumv>0,cumpv/np.where(cumv>0,cumv,1),np.nan)
        bu=np.zeros(len(sess),bool);be=np.zeros(len(sess),bool)
        bu[2:]=l[2:]-h[:-2]>cfg.min_gap_points
        be[2:]=l[:-2]-h[2:]>cfg.min_gap_points
        def recent(flags):
            r=np.zeros(len(flags),bool);last=-10**9
            for j,fl in enumerate(flags):
                if fl:last=j
                r[j]=j-last<=cfg.fvg_age_bars
            return r
        vwap[sess]=vw;valid[sess]=True;bull_fvg[sess]=bu;bear_fvg[sess]=be
        bull_recent[sess]=recent(bu);bear_recent[sess]=recent(be)
        prev_close[sess[1:]]=c[:-1]
        d=c-vw;k=np.arange(1,len(d)+1)
        s1=np.cumsum(np.nan_to_num(d));s2=np.cumsum(np.nan_to_num(d)**2)
        with np.errstate(invalid='ignore',divide='ignore'):
            var=(s2-s1**2/k)/np.maximum(k-1,1)
            z=np.where((k>=6)&(var>0),d/np.sqrt(np.where(var>0,var,1)),np.nan)
        dev_z[sess]=z  # causal: uses deviations up to and including bar j only
        sess_idx[sess]=np.arange(len(sess))
        for j in range(lb,len(sess)):  # previous lb bars only, current bar excluded
            hh[sess[j]]=h[j-lb:j].max();ll[sess[j]]=l[j-lb:j].min()
        post=sess[required_orb:]
        orb_complete[post]=True;orb_h[post]=h[:required_orb].max();orb_l[post]=l[:required_orb].min()
        o0=float(out['open'].to_numpy(float)[sess[0]])
        orb_ret[post]=(c[required_orb-1]-o0)/o0 if o0>0 else np.nan
    out['vwap']=vwap;out['orb_h']=orb_h;out['orb_l']=orb_l;out['orb_complete']=orb_complete
    out['bull_fvg']=bull_fvg;out['bear_fvg']=bear_fvg;out['bull_recent']=bull_recent
    out['bear_recent']=bear_recent;out['valid_session']=valid
    out['prev_close']=prev_close;out['dev_z']=dev_z
    out['sess_idx']=sess_idx;out['orb_ret']=orb_ret;out['hh_n']=hh;out['ll_n']=ll
    out['session_bars']=required_bars
    return out


def signal_at(row:pd.Series)->int:
    if not (bool(row.valid_session and row.orb_complete) and np.isfinite(row.vwap)):
        return 0
    short=(row.high>row.orb_h and row.close<row.orb_h and row.close>row.vwap and bool(row.bear_recent))
    long=(row.low<row.orb_l and row.close>row.orb_l and row.close<row.vwap and bool(row.bull_recent))
    return -1 if short and not long else (1 if long and not short else 0)


def plan_trade(row:pd.Series,cfg:Config)->Optional[tuple[int,float,float]]:
    """(direction, stop, target) decided on the CLOSED signal bar; None = no trade.
    Rules are fixed before any test (pre-registration), see research_registry."""
    tick=cfg.buffer_ticks*cfg.tick_size
    if cfg.strategy=='NO_TRADE':
        return None
    if cfg.strategy=='B_SWEEP_FVG_VWAP':
        d=signal_at(row)
        if d==0:return None
        stop=float(row.low-tick) if d==1 else float(row.high+tick)
        return d,stop,float(row.vwap)
    if not (bool(row.valid_session and row.orb_complete) and np.isfinite(row.vwap)):
        return None
    if cfg.strategy=='A_ORB_MOMENTUM':
        pc=row.get('prev_close',np.nan)
        if not np.isfinite(pc):return None
        mid=(float(row.orb_h)+float(row.orb_l))/2
        if pc<=row.orb_h<row.close and row.close>row.vwap:
            d=1
        elif pc>=row.orb_l>row.close and row.close<row.vwap:
            d=-1
        else:
            return None
        risk=abs(float(row.close)-mid)
        return d,mid,float(row.close)+d*cfg.a_target_r*risk
    if cfg.strategy=='C_VWAP_ZREVERSION':
        z=row.get('dev_z',np.nan)
        if not np.isfinite(z):return None
        if z<=-cfg.c_entry_z and row.close>row.open:
            return 1,float(row.low-tick),float(row.vwap)
        if z>=cfg.c_entry_z and row.close<row.open:
            return -1,float(row.high+tick),float(row.vwap)
        return None
    if cfg.strategy=='D_INTRADAY_MOMENTUM':
        # Signal on the bar that closes 30 minutes before the session end; direction = sign of the
        # first-30-minute return. Exit is mostly the session close; stop/target scale with the ORB width.
        nb=int(row.get('session_bars',0)) or None
        width=float(row.orb_h)-float(row.orb_l);r=row.get('orb_ret',np.nan)
        if nb is None or int(row.sess_idx)!=nb-6-1 or not np.isfinite(r) or r==0 or width<=0:
            return None
        d=1 if r>0 else -1
        return d,float(row.close)-d*width,float(row.close)+d*cfg.d_target_r*width
    if cfg.strategy=='E_SQUEEZE_BREAKOUT':
        hh_,ll_=row.get('hh_n',np.nan),row.get('ll_n',np.nan)
        width=float(row.orb_h)-float(row.orb_l)
        if not (np.isfinite(hh_) and np.isfinite(ll_)) or width<=0:
            return None
        rng=hh_-ll_
        if not (0<rng<=cfg.e_squeeze*width):
            return None
        if row.close>hh_ and row.close>row.vwap:
            stop=float(ll_-tick);return 1,stop,float(row.close)+cfg.e_target_r*(float(row.close)-stop)
        if row.close<ll_ and row.close<row.vwap:
            stop=float(hh_+tick);return -1,stop,float(row.close)-cfg.e_target_r*(stop-float(row.close))
        return None
    raise ValueError(cfg.strategy)


def order_budget(equity:float,cfg:Config)->float:
    # Realized balance only. Drawdown reduces budget again automatically.
    steps=math.floor(max(0.0,equity-cfg.initial_equity)/cfg.budget_profit_step_usd+EPS)
    return min(cfg.budget_ceiling_usd,cfg.order_budget_usd+steps*cfg.budget_increase_step_usd)


def order_limits(equity:float,cfg:Config,day_pnl:float=0.0,day_gross_loss:Optional[float]=None)->dict:
    """V3.2.2 P0: the daily budget is consumed by GROSS realized losses of the day; winning
    trades never replenish it. day_gross_loss=None keeps the V2 single-number call for tests
    where only losses happened (then gross == -min(0, day_pnl))."""
    budget=order_budget(equity,cfg)
    daily_ceiling=min(2*budget*cfg.stop_budget_fraction,
                      max(0,equity-day_pnl)*cfg.daily_loss_fraction)
    gross=-min(0.0,day_pnl) if day_gross_loss is None else max(0.0,day_gross_loss)
    remaining=max(0.0,daily_ceiling-gross)
    risk=min(budget*cfg.stop_budget_fraction,equity*cfg.max_risk_equity_fraction,remaining)
    return {'budget_usd':budget,'planned_loss_cap_usd':max(0.0,risk),
            'daily_loss_ceiling_usd':daily_ceiling,'remaining_daily_risk_usd':remaining}


def _floor_step(value:float,step:float)->float:
    return max(0.,math.floor(value/step+EPS)*step)


def position_size(equity:float,stop_loss_per_unit:float,entry_price:float,cfg:Config,
                  day_pnl:float=0.0,day_gross_loss:Optional[float]=None)->float:
    """Size by three hard limits: allocated capital, total account risk and notional exposure.

    Expected costs are INCLUDED in stop_loss_per_unit. Does not guarantee stop fills.
    VERIFIED_COLLATERAL is unavailable until broker specs and margin are verified.
    """
    if not all(map(math.isfinite,(equity,stop_loss_per_unit,entry_price))) or min(equity,stop_loss_per_unit,entry_price)<=0:
        return 0.0
    capital_per_unit=(entry_price*cfg.point_value if cfg.allocation_mode=='NOTIONAL'
                      else cfg.margin_per_unit_usd)
    notional_per_unit=entry_price*cfg.point_value
    if not (capital_per_unit>0 and notional_per_unit>0):return 0.
    # A single unit must satisfy the user's 50% rule, otherwise reducing qty cannot fix it.
    if stop_loss_per_unit>cfg.stop_budget_fraction*capital_per_unit+EPS:
        return 0.
    caps=order_limits(equity,cfg,day_pnl,day_gross_loss)
    qty=min(cfg.max_quantity,
            caps['budget_usd']/capital_per_unit,
            caps['planned_loss_cap_usd']/stop_loss_per_unit,
            equity*cfg.max_notional_fraction_of_equity/notional_per_unit)
    qty=_floor_step(qty,cfg.quantity_step)
    return round(qty,10) if qty+EPS>=cfg.min_quantity else 0.


def _half_cost_points(bar:pd.Series,cfg:Config)->float:
    """Half spread + slippage. Uses observed bar spread when the data carries bid/ask."""
    spread=bar['spread'] if 'spread' in bar.index and pd.notna(bar['spread']) else cfg.entry_spread_points
    return float(spread)/2+cfg.slippage_points_per_side


def barrier_event(high:float,low:float,stop:float,target:float,direction:int)->Optional[str]:
    sh=low<=stop if direction==1 else high>=stop
    th=high>=target if direction==1 else low<=target
    return 'STOP' if sh else ('TARGET' if th else None)


def exit_fill_price(open_price:float,high:float,low:float,stop:float,target:float,
                    direction:int,adverse_half_spread_slippage:float,
                    stop_fill_mode:str='LEVEL')->tuple[Optional[str],Optional[float]]:
    """Stops gap through at adverse opening, not at theoretical stop. TP never fills better than its limit.

    If both intrabar barriers hit, assume STOP first. No optimistic stop guarantee.
    """
    if (direction==1 and open_price<=stop) or (direction==-1 and open_price>=stop):
        return 'STOP_GAP',open_price-direction*adverse_half_spread_slippage
    event=barrier_event(high,low,stop,target,direction)
    if event=='STOP':
        worst=(low if direction==1 else high) if stop_fill_mode=='BAR_EXTREME' else stop
        return event,worst-direction*adverse_half_spread_slippage
    if event=='TARGET':return event,target-direction*adverse_half_spread_slippage
    return None,None


def bootstrap_daily_mean(rets:np.ndarray,seed:int=42,rep:int=1000):
    if len(rets)<10:return None
    rng=np.random.default_rng(seed)
    return [float(np.quantile([np.mean(rng.choice(rets,size=len(rets),replace=True)) for _ in range(rep)],q)) for q in (.025,.975)]


def calculate_metrics(trades:list[dict],daily_pnl:dict[str,float],cfg:Config)->dict:
    pnl=np.array([t['net_pnl'] for t in trades],dtype=float)
    pos=pnl[pnl>0];neg=pnl[pnl<0]
    values=np.array(list(daily_pnl.values()),dtype=float)
    returns=values/cfg.initial_equity
    sd=float(np.std(returns,ddof=1)) if len(values)>1 else 0.
    downside=float(np.sqrt(np.mean(np.minimum(0,returns)**2))) if len(values) else 0.
    eq=np.r_[cfg.initial_equity,cfg.initial_equity+np.cumsum(values)]
    peaks=np.maximum.accumulate(eq);mdd=float((eq/peaks-1).min());max_dd=float((eq-peaks).min())
    return {
        'trades':len(trades),'winning_trades':int(np.sum(pnl>0)),
        'losing_trades':int(np.sum(pnl<0)),
        'win_rate':float(np.mean(pnl>0)) if len(pnl) else None,
        'net_pnl':float(pnl.sum()),
        'profit_factor':float(pos.sum()/abs(neg.sum())) if len(neg) else None,
        'expectancy_usd':float(pnl.mean()) if len(pnl) else None,
        'expectancy_R':float(np.mean([t['net_pnl']/t['planned_loss_usd'] for t in trades])) if len(pnl) else None,
        'max_drawdown_realized_fraction':mdd,
        'recovery_factor_realized':float(pnl.sum()/abs(max_dd)) if max_dd<0 else None,
        'sharpe_daily_252':float(returns.mean()/sd*np.sqrt(252)) if sd>0 else None,
        'sortino_daily_252':float(returns.mean()/downside*np.sqrt(252)) if downside>0 else None,
        'days_in_sample':len(values),
        'bootstrap_CI_95_daily_mean_return_naive':bootstrap_daily_mean(returns,cfg.seed),
        'initial_equity_usd':cfg.initial_equity,
        'final_equity_usd':float(eq[-1]),
        'max_order_budget_usd_observed':max([t['order_budget_usd'] for t in trades],default=None),
        'max_planned_loss_usd_observed':max([t['planned_loss_usd'] for t in trades],default=None),
        'gapped_stop_count':sum(t['exit_reason']=='STOP_GAP' for t in trades),
        'status':'RESEARCH_ONLY_UNVALIDATED',
        'caveat':'Bar fills approximated; unrealized drawdowns not measured. Outside-sample and broker spread/slippage calibration missing.'
    }


def backtest(df:pd.DataFrame,cfg:Config)->dict:
    cfg.validate()
    f=compute_features(df,cfg)
    dates=list(dict.fromkeys(f.date.tolist()))
    daily_pnl={d:0.0 for d in dates};counts={d:0 for d in dates};gross_loss={d:0.0 for d in dates}
    equity=cfg.initial_equity;trades=[];rejections=[]
    # Cheap prefilter equivalent to signal_at's first guard (speed only, same semantics).
    pre=(f['valid_session'].to_numpy(bool)&f['orb_complete'].to_numpy(bool)
         &np.isfinite(f['vwap'].to_numpy(float)))
    i=0
    while i<len(f)-1:
        if not pre[i]:i+=1;continue
        row=f.iloc[i];plan=plan_trade(row,cfg)
        if plan is None:i+=1;continue
        direction,stop,target=plan
        nxt=f.iloc[i+1];day=row['date']
        if nxt['date']!=day or not bool(nxt.valid_session) or nxt.clock>=cfg.session_end:
            rejections.append({'time':row.timestamp.isoformat(),'reason':'NO_NEXT_EXECUTABLE_BAR'});i+=1;continue
        if counts[day]>=cfg.max_trades_per_day:
            rejections.append({'time':row.timestamp.isoformat(),'reason':'DAY_TRADE_COUNT_LIMIT'});i+=1;continue
        if order_limits(equity,cfg,daily_pnl[day],gross_loss[day])['planned_loss_cap_usd']<=0:
            rejections.append({'time':row.timestamp.isoformat(),'reason':'DAY_LOSS_LIMIT'});i+=1;continue
        half=_half_cost_points(nxt,cfg)
        entry=float(nxt.open)+direction*half
        # stop/target come from plan_trade and are FROZEN on the signal bar.
        # Conservative net stop/target estimates include modeled spread/slippage/commissions.
        planned_stop_fill=stop-direction*half
        planned_tp_fill=target-direction*half
        stop_points=direction*(entry-planned_stop_fill)
        reward_points=direction*(planned_tp_fill-entry)
        if (direction==1 and float(nxt.open)<=stop) or (direction==-1 and float(nxt.open)>=stop):
            # v2 entered and was stopped instantly on the same open; a real stop order would be invalid.
            rejections.append({'time':row.timestamp.isoformat(),'reason':'ENTRY_OPEN_THROUGH_STOP'})
            i+=1;continue
        costs=2*cfg.commission_per_side+2*cfg.cost_pct_notional_per_side*entry*cfg.point_value
        loss_unit=stop_points*cfg.point_value+costs
        gain_unit=reward_points*cfg.point_value-costs
        if stop_points<=0 or gain_unit<=0 or loss_unit<=0 or gain_unit/loss_unit<cfg.min_net_rr:
            rejections.append({'time':row.timestamp.isoformat(),'reason':'BAD_STOP_OR_NET_RR',
                               'net_rr':gain_unit/loss_unit if loss_unit>0 else None})
            i+=1;continue
        qty=position_size(equity,loss_unit,entry,cfg,day_pnl=daily_pnl[day],day_gross_loss=gross_loss[day])
        if qty<=0:
            rejections.append({'time':row.timestamp.isoformat(),'reason':'NO_SIZE_UNDER_70_USD_BUDGET_OR_BROKER_SPEC'});i+=1;continue
        event='TIMEOUT';exit_i=None;filled=None;session_ended=False
        for j in range(i+1,min(len(f),i+1+cfg.max_hold_bars)):
            b=f.iloc[j]
            if b['date']!=day or not bool(b.valid_session):
                session_ended=True;break
            half_exit=_half_cost_points(b,cfg)
            event_candidate,fill=exit_fill_price(float(b.open),float(b.high),float(b.low),
                                                 stop,target,direction,half_exit,cfg.stop_fill_mode)
            if event_candidate:
                event=event_candidate;exit_i=j;filled=fill;break
            exit_i=j;filled=float(b.close)-direction*half_exit
        else:
            session_ended=exit_i is not None and (exit_i+1>=len(f) or f.iloc[exit_i+1]['date']!=day
                                                  or not bool(f.iloc[exit_i+1].valid_session))
        if exit_i is None:
            rejections.append({'time':row.timestamp.isoformat(),'reason':'NO_EXIT_BAR'});i+=1;continue
        if event=='TIMEOUT':event='SESSION_END' if session_ended else 'HOLD_LIMIT'
        actual_loss_cap=order_limits(equity,cfg,daily_pnl[day],gross_loss[day])['planned_loss_cap_usd']
        exit_costs_actual=2*cfg.commission_per_side+cfg.cost_pct_notional_per_side*(entry+filled)*cfg.point_value
        net_pnl=(direction*(filled-entry)*cfg.point_value-exit_costs_actual)*qty
        budget=order_budget(equity,cfg)
        cap_per_unit=(entry*cfg.point_value if cfg.allocation_mode=='NOTIONAL' else cfg.margin_per_unit_usd)
        capital_allocated=qty*cap_per_unit
        initial_loss=qty*loss_unit
        if initial_loss>min(budget*cfg.stop_budget_fraction,equity*cfg.max_risk_equity_fraction,actual_loss_cap)+1e-6:
            raise AssertionError('Position risk invariant violated')
        if capital_allocated>budget+1e-6 or initial_loss>capital_allocated*.5+1e-6:
            raise AssertionError('Allocated order capital invariant violated')
        equity+=net_pnl;daily_pnl[day]+=net_pnl;counts[day]+=1;gross_loss[day]+=max(0.0,-net_pnl)
        trades.append({'date':str(day),'signal_timestamp':row.timestamp.isoformat(),
                       'entry_timestamp':nxt.timestamp.isoformat(),
                       'exit_timestamp':f.iloc[exit_i].timestamp.isoformat(),
                       'symbol':cfg.symbol,'strategy':cfg.strategy,'side':'LONG' if direction==1 else 'SHORT',
                       'quantity':qty,'entry':entry,'stop':stop,'target_frozen':target,
                       'exit':filled,'exit_reason':event,
                       'order_budget_usd':round(budget,2),
                       'capital_allocated_usd':round(capital_allocated,4),
                       'planned_loss_usd':round(initial_loss,4),
                       'planned_loss_frac_allocated':round(initial_loss/capital_allocated,6),
                       'net_pnl':round(net_pnl,4),
                       'point_value':cfg.point_value,
                       'data_status':'NOT_CLAIMED_VALIDATED',
                       'method':'BAR_ONLY_GAP_ADVERSE_OPEN_STOP_FIRST'})
        i=exit_i+1
    valid_days=int(f.groupby('date')['valid_session'].any().sum()) if not f.empty else 0
    return {'trades':trades,'rejections':rejections,'daily_pnl':daily_pnl,
            'metrics':calculate_metrics(trades,daily_pnl,cfg),
            'data_quality':{'complete_sessions':valid_days,'total_dates':len(dates),
                            'skipped_incomplete_sessions':len(dates)-valid_days}}


def main():
    ap=argparse.ArgumentParser(description='OFFLINE ONLY low-budget causal bar backtest; no broker')
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    cfg=Config(**json.loads(a.config.read_text(encoding='utf-8')))
    cfg.validate()
    df=read_bars(a.data,cfg)
    res=backtest(df,cfg)
    res['provenance']={'data_sha256':sha256(a.data.read_bytes()).hexdigest(),
                       'config_sha256':sha256(a.config.read_bytes()).hexdigest(),
                       'input_filename':a.data.name,
                       'timestamp_definition':'bar_start_with_offset',
                       'run_mode':'OFFLINE_RESEARCH_ONLY',
                       'live_order_connections':False,
                       'independent_oos_validation':False,
                       'bid_ask_tick_data_available':'spread' in df.columns,
                       'market_data_provenance_verified_automatically':False,
                       'margin_spec_verified':cfg.broker_spec_verified,
                       'caveats':'OHLC execution cannot prove fills or profitability'}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps({'config':asdict(cfg),
        'metrics':res['metrics'],'data_quality':res['data_quality'],
        'provenance':res['provenance']},indent=2,ensure_ascii=False),encoding='utf-8')
    pd.DataFrame(res['trades']).to_csv(a.out/'trades.csv',index=False)
    pd.DataFrame(res['rejections']).to_csv(a.out/'rejections.csv',index=False)
    pd.Series(res['daily_pnl'],name='net_pnl').to_csv(a.out/'daily_pnl.csv')
    print(json.dumps({'trades':len(res['trades']),'data_quality':res['data_quality'],
                      'status':'OFFLINE_RESEARCH_ONLY_NOT_VALIDATED','output':str(a.out)},ensure_ascii=False))

if __name__=='__main__': main()
