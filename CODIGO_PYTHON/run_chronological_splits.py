#!/usr/bin/env python3
"""Date split runner with unchanged frozen strategy. NOT an OOS certification.

Must freeze endpoints and strategy BEFORE evaluating holdout. Run requires data from an
independently licensed source; does not optimize strategy or certify fill assumptions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import pandas as pd
from run_backtest import Config, read_bars, backtest


def run_splits(data:Path,config:Path,train_end:str,validation_end:str,out:Path):
    cfg=Config(**json.loads(config.read_text(encoding='utf8')))
    cfg.validate()
    data_df=read_bars(data,cfg)
    if not train_end < validation_end:
        raise ValueError('Require train_end < validation_end, YYYY-MM-DD')
    dates=data_df['local'].dt.strftime('%Y-%m-%d')
    masks={'TRAIN':dates<=train_end,
           'VALIDATION':(dates>train_end)&(dates<=validation_end),
           'HOLDOUT':dates>validation_end}
    out.mkdir(parents=True,exist_ok=True)
    summary={'status':'RESEARCH_ONLY_NO_OOS_CERTIFICATION',
             'warning':'Split dates must be preregistered; script cannot verify whether holdout was previously inspected.',
             'train_end':train_end,'validation_end':validation_end,
             'data_sha256':sha256(data.read_bytes()).hexdigest(),
             'config_sha256':sha256(config.read_bytes()).hexdigest(),
             'frozen_config':asdict(cfg),'splits':{}}
    for name,mask in masks.items():
        df=data_df.loc[mask].copy().reset_index(drop=True)
        if df.empty:
            summary['splits'][name]={'status':'EMPTY','num_bars':0}
            continue
        # Each independent period begins with initial 5k simulated equity;
        # results do not imply a continuous account equity trajectory.
        result=backtest(df,cfg)
        summary['splits'][name]={'status':'RUN_UNVERIFIED_DATA',
                                 'num_bars':len(df),
                                 'metrics':result['metrics'],
                                 'quality':result['data_quality']}
        pd.DataFrame(result['trades']).to_csv(out/f'{name.lower()}_trades.csv',index=False)
    (out/'split_report.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Chronological date splits; research-only, no model selection')
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--train-end',required=True)
    p.add_argument('--validation-end',required=True)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    res=run_splits(a.data,a.config,a.train_end,a.validation_end,a.out)
    print(json.dumps({n:{'status':v['status'],'bars':v['num_bars']} for n,v in res['splits'].items()}))
