"""Append-only, hash-chained research registry (V3.2.2 `research_registry`). RESEARCH ONLY.

Every hypothesis must be PRE-REGISTERED (rules, symbol, costs, primary metric, splits and the
selection criterion) before any RESULT can be recorded for it. Each RESULT increments the trial
count used by the Deflated Sharpe Ratio, so repeated tries are never hidden. REJECTED and
NO_EDGE outcomes are kept. Any edit of a past line breaks the chain and `verify()` fails.
"""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = '0' * 64
REQUIRED_SPEC = ('hypothesis', 'rules', 'symbol', 'timeframe', 'costs', 'primary_metric', 'splits', 'selection_criterion')


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


def sha(obj) -> str:
    return hashlib.sha256(_canon(obj).encode()).hexdigest()


class RegistryError(ValueError):
    pass


class ResearchRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    # ---------------- reading
    def entries(self) -> list[dict]:
        return [json.loads(l) for l in self.path.read_text(encoding='utf-8').splitlines() if l.strip()]

    def verify(self) -> bool:
        prev = GENESIS
        for e in self.entries():
            body = {k: v for k, v in e.items() if k != 'hash'}
            if e.get('prev') != prev or sha(body) != e.get('hash'):
                raise RegistryError(f"Chain broken at seq {e.get('seq')}")
            prev = e['hash']
        return True

    def spec(self, hid: str) -> dict | None:
        for e in self.entries():
            if e['kind'] == 'PREREGISTER' and e['hypothesis_id'] == hid:
                return e
        return None

    def n_trials(self, hid: str | None = None) -> int:
        return sum(e['kind'] == 'RESULT' and (hid is None or e['hypothesis_id'] == hid) for e in self.entries())

    # ---------------- writing
    def _append(self, kind: str, actor: str, payload: dict) -> dict:
        self.verify()
        es = self.entries()
        body = {'seq': len(es), 'kind': kind, 'actor': actor,
                'at_utc': datetime.now(timezone.utc).isoformat(), 'prev': es[-1]['hash'] if es else GENESIS, **payload}
        body['hash'] = sha(body)
        with self.path.open('a', encoding='utf-8') as fh:
            fh.write(_canon(body) + '\n')
        return body

    def preregister(self, hid: str, spec: dict, actor: str = 'D02') -> dict:
        missing = [k for k in REQUIRED_SPEC if k not in spec]
        if missing:
            raise RegistryError(f'Pre-registration incomplete: {missing}')
        if self.spec(hid):
            raise RegistryError(f'{hid} already pre-registered; register a new id for a new version')
        return self._append('PREREGISTER', actor, {'hypothesis_id': hid, 'spec': spec, 'spec_sha256': sha(spec)})

    def record_result(self, hid: str, *, dataset_sha256: str, code_sha256: str, params: dict, seed: int,
                      period: dict, metrics: dict, verdict: str, actor: str = 'D02') -> dict:
        pre = self.spec(hid)
        if not pre:
            raise RegistryError(f'{hid} has no pre-registration: results cannot be recorded')
        if verdict not in ('NO_DATA_NO_TRADE', 'NO_EDGE_NO_TRADE', 'CANDIDATE_FOR_REVIEW', 'REJECTED', 'ERROR'):
            raise RegistryError(f'Unknown verdict {verdict}')
        return self._append('RESULT', actor, {'hypothesis_id': hid, 'spec_sha256': pre['spec_sha256'],
                                              'dataset_sha256': dataset_sha256, 'code_sha256': code_sha256,
                                              'params': params, 'seed': seed, 'period': period,
                                              'metrics': metrics, 'verdict': verdict,
                                              'trial_number': self.n_trials(hid) + 1})

    def reject(self, hid: str, reason: str, actor: str) -> dict:
        if not self.spec(hid):
            raise RegistryError(f'{hid} unknown')
        return self._append('REJECT', actor, {'hypothesis_id': hid, 'reason': reason})
