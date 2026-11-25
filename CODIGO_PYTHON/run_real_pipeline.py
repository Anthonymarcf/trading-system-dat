#!/usr/bin/env python3
"""One-shot REAL-DATA pipeline to run on the user's PC (network must reach datafeed.dukascopy.com).

  python run_real_pipeline.py --start 2024-11-01 --end 2026-11-13 --work ..\\datos_reales

Steps: download XAUUSD and NAS100 bid/ask ticks (market_data_pipeline.py, UTC hours 13-20, weekdays) -> 5m bars
-> QA -> holdout-free copy -> backtest, TRAIN/VALIDATION split, walk-forward and the
pre-registered research cycle (hypotheses A-E vs NO_TRADE, parameter search on TRAIN with PBO), all on dates <= --validation-end.
No broker, no orders. The HOLDOUT dates are fixed here BEFORE any result is seen.
"""
import argparse, json, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def run(args):
    print('>>',' '.join(map(str,args)),flush=True)
    subprocess.run([sys.executable,*map(str,args)],check=True,cwd=HERE)

ap=argparse.ArgumentParser()
ap.add_argument('--start',default='2024-11-01');ap.add_argument('--end',default='2026-11-13')
ap.add_argument('--train-end',default='2025-10-31');ap.add_argument('--validation-end',default='2026-04-30')
ap.add_argument('--work',type=Path,required=True);ap.add_argument('--config',default=None,help='override config (only with a single --symbols)')
ap.add_argument('--symbols',nargs='+',default=['XAUUSD','NAS100'])
ap.add_argument('--skip-download',action='store_true',help='use data already in --work (verified by CI against its SHA256 manifest)')
a=ap.parse_args();w=a.work.resolve();w.mkdir(parents=True,exist_ok=True)
CONFIGS={'XAUUSD':'config_xauusd_dukascopy.json','NAS100':'config_nas100_dukascopy.json'}
# V3.2.2: ticks bid/ask for both instruments, resumable, gaps documented, nothing filled.
if a.config and len(a.symbols)>1: ap.error('--config can only be used with one symbol')
# Always run the downloader: cached hours cost nothing and failed hours from an earlier run are retried.
missing=[] if a.skip_download else list(a.symbols)
if missing:
    rc=subprocess.run([sys.executable,'market_data_pipeline.py','--symbols',*missing,'--start',a.start,'--end',a.end,
                       '--work',w],cwd=HERE).returncode
    if rc:  # some hours failed: they are listed in <SYM>_gaps.json and retried on the next run; never filled
        print('WARNING: download incomplete; see DATA_QUALITY_REPORT.md. Re-run the same command to resume.',flush=True)
import pandas as pd
for sym in a.symbols:
    bars=w/f'{sym}_5m_bidask_dukascopy.csv'; cfgf=a.config or CONFIGS[sym]
    if not bars.exists() or bars.stat().st_size<100:
        print(json.dumps({'symbol':sym,'status':'NO_DATA_NO_TRADE'}));continue
    gaps=json.loads((w/f'{sym}_gaps.json').read_text()) if (w/f'{sym}_gaps.json').exists() else {}
    if gaps.get('failed_hours'):  # incomplete download: do not research on a partial sample
        print(json.dumps({'symbol':sym,'status':'DOWNLOAD_INCOMPLETE_RERUN','failed_hours':len(gaps['failed_hours'])}));continue
    # Seal the HOLDOUT: every step reads a copy that ends at --validation-end.
    cfg_tz=json.loads((HERE/cfgf).read_text(encoding='utf-8')).get('timezone','America/New_York')
    raw=pd.read_csv(bars); ts=pd.to_datetime(raw['timestamp'],utc=True).dt.tz_convert(cfg_tz)
    sealed=w/f'{sym}_5m_SIN_HOLDOUT.csv'; out=w/sym
    raw.loc[ts.dt.strftime('%Y-%m-%d')<=a.validation_end].to_csv(sealed,index=False)
    run(['run_backtest.py','--data',sealed,'--config',cfgf,'--out',out/'backtest_train_validation'])
    run(['run_chronological_splits.py','--data',sealed,'--config',cfgf,'--train-end',a.train_end,
         '--validation-end',a.validation_end,'--out',out/'splits'])
    run(['walk_forward.py','--data',sealed,'--config',cfgf,'--until',a.validation_end,'--out',out/'walk_forward'])
    run(['research_runner.py','--data',sealed,'--config',cfgf,'--train-end',a.train_end,
         '--validation-end',a.validation_end,'--out',out/'research'])
    run(['param_search.py','--data',sealed,'--config',cfgf,'--train-end',a.train_end,
         '--validation-end',a.validation_end,'--out',out/'research'])
print(json.dumps({'done':True,'work':str(w),'holdout':'SEALED_NOT_READ'}))
