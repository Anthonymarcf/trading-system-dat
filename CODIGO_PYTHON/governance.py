"""Governance runtime (V3.2.2): roles D01-D05, Trading Committee with binding D03 veto,
fail-closed pre-trade gate, hash-chained event log, pinned risk policy and a secret scanner.

This is a LOCAL, single-process reference implementation with deterministic tests. It is not yet
a durable multi-service backend: identities are in-process tokens, not signed credentials.
LIVE does not exist as an approvable stage.
"""
from __future__ import annotations
import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType

DEPARTMENTS = ('D01', 'D02', 'D03', 'D04', 'D05')
OWNER = 'OWNER'
PERMISSIONS = MappingProxyType({
    'D01': frozenset({'publish_market_context', 'block_for_data_quality', 'vote'}),
    'D02': frozenset({'preregister', 'run_backtest', 'record_result', 'submit_proposal', 'reject_hypothesis', 'vote'}),
    'D03': frozenset({'risk_review', 'veto', 'vote', 'revoke'}),
    'D04': frozenset({'run_synthetic_demo', 'mt5_read_only', 'vote', 'block_for_technical'}),
    'D05': frozenset({'audit', 'record_minutes', 'vote', 'revoke'}),
    OWNER: frozenset({'confirm_budget_basis', 'propose_policy_change'}),
})
# Nobody holds these in V3.2.2, by construction.
FORBIDDEN_ACTIONS = frozenset({'change_risk_policy', 'enable_live', 'order_send', 'override_veto', 'approve_live'})
STAGES = ('RESEARCH', 'BACKTEST', 'DEMO_SYNTHETIC', 'MT5_READ_ONLY', 'BROKER_DEMO')
LIVE_TRADING_ENABLED = False  # module constant; there is no setter and no stage that flips it
GATE_CODES = ('NO_MARKET_DATA', 'STALE_FEED', 'UNVERIFIED_BROKER', 'UNKNOWN_BUDGET_BASIS', 'FAILED_BACKTEST',
              'RISK_REJECT', 'SECURITY_REJECT', 'COMMITTEE_MISSING', 'LIVE_DISABLED')


class GovernanceError(PermissionError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


# ------------------------------------------------------------------ identities
class IdentityProvider:
    """Issues one HMAC-bound identity per role. An actor cannot claim another role's identity."""

    def __init__(self):
        self._key = secrets.token_bytes(32)

    def issue(self, role: str) -> 'Identity':
        if role not in PERMISSIONS:
            raise GovernanceError(f'Unknown role {role}')
        nonce = secrets.token_hex(8)
        return Identity(role, nonce, hmac.new(self._key, f'{role}:{nonce}'.encode(), 'sha256').hexdigest())

    def check(self, ident: 'Identity', action: str) -> None:
        good = hmac.new(self._key, f'{ident.role}:{ident.nonce}'.encode(), 'sha256').hexdigest()
        if not hmac.compare_digest(good, ident.tag):
            raise GovernanceError('Forged identity')
        if action in FORBIDDEN_ACTIONS:
            raise GovernanceError(f'{action} is not grantable in V3.2.2')
        if action not in PERMISSIONS[ident.role]:
            raise GovernanceError(f'{ident.role} may not {action}')


@dataclass(frozen=True)
class Identity:
    role: str
    nonce: str
    tag: str

    def __repr__(self):  # never print the tag
        return f'Identity({self.role})'


# ------------------------------------------------------------------ event log
class EventLog:
    """Append-only, hash-chained. Actor is taken from a verified identity, never from the payload."""

    def __init__(self, path: Path, idp: IdentityProvider):
        self.path = Path(path); self.idp = idp
        self.path.parent.mkdir(parents=True, exist_ok=True); self.path.touch(exist_ok=True)

    def entries(self):
        return [json.loads(l) for l in self.path.read_text(encoding='utf-8').splitlines() if l.strip()]

    def verify(self) -> bool:
        prev = '0' * 64
        for e in self.entries():
            body = {k: v for k, v in e.items() if k != 'hash'}
            if body.get('prev') != prev or hashlib.sha256(_canon(body).encode()).hexdigest() != e['hash']:
                raise GovernanceError(f"Event log tampered at seq {e.get('seq')}")
            prev = e['hash']
        return True

    def append(self, ident: Identity, action: str, payload: dict) -> dict:
        self.idp.check(ident, action)
        if 'actor' in payload or 'role' in payload:
            raise GovernanceError('Payload may not set actor/role')
        self.verify(); es = self.entries()
        body = {'seq': len(es), 'at_utc': _now(), 'role': ident.role, 'action': action,
                'prev': es[-1]['hash'] if es else '0' * 64, 'payload': payload}
        body['hash'] = hashlib.sha256(_canon(body).encode()).hexdigest()
        with self.path.open('a', encoding='utf-8') as fh:
            fh.write(_canon(body) + '\n')
        return body


# ------------------------------------------------------------------ risk policy pin
def policy_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pinned_policy(path: Path, lock: Path) -> MappingProxyType:
    """Refuse to run if the policy file differs from the owner-pinned hash."""
    expected = Path(lock).read_text(encoding='utf-8').split()[0]
    if policy_sha256(path) != expected:
        raise GovernanceError('Risk policy changed without owner re-pin (D03/D05 gate)')
    pol = json.loads(Path(path).read_text(encoding='utf-8'))
    if pol['flags'].get('live_trading_enabled') is not False:
        raise GovernanceError('live_trading_enabled must be false in V3.2.2')
    return MappingProxyType(pol)


# ------------------------------------------------------------------ committee
@dataclass
class Proposal:
    proposal_id: str
    stage: str
    submitted_by: str
    evidence_sha256: str
    state: str = 'SUBMITTED'
    version: int = 1
    votes: dict = field(default_factory=dict)
    history: list = field(default_factory=list)


class Committee:
    QUORUM = 3

    def __init__(self, idp: IdentityProvider, log: EventLog):
        self.idp = idp; self.log = log; self.proposals: dict[str, Proposal] = {}

    def submit(self, ident: Identity, proposal_id: str, stage: str, evidence_sha256: str) -> Proposal:
        self.idp.check(ident, 'submit_proposal')
        if stage == 'LIVE' or stage not in STAGES:
            raise GovernanceError(f'Stage {stage} cannot be approved by the Committee')
        if not re.fullmatch(r'[0-9a-f]{64}', evidence_sha256 or ''):
            raise GovernanceError('Evidence hash required')
        if proposal_id in self.proposals:
            raise GovernanceError('Duplicate proposal id; create a new version')
        p = Proposal(proposal_id, stage, ident.role, evidence_sha256)
        self.proposals[proposal_id] = p
        self.log.append(ident, 'submit_proposal', {'proposal_id': proposal_id, 'stage': stage, 'evidence': evidence_sha256})
        return p

    def vote(self, ident: Identity, proposal_id: str, decision: str, reason: str) -> Proposal:
        self.idp.check(ident, 'vote')
        p = self.proposals[proposal_id]
        if p.state not in ('SUBMITTED',):
            raise GovernanceError(f'Proposal is {p.state}')
        if ident.role in p.votes:
            raise GovernanceError('Duplicate vote')
        if decision == 'VETO':
            self.idp.check(ident, 'veto')  # only D03
        elif decision not in ('APPROVE', 'REJECT'):
            raise GovernanceError('Unknown decision')
        if ident.role == p.submitted_by and decision == 'APPROVE':
            raise GovernanceError('Author cannot self-approve')
        p.votes[ident.role] = decision
        self.log.append(ident, 'vote', {'proposal_id': proposal_id, 'decision': decision, 'reason': reason})
        self._resolve(p)
        return p

    def _resolve(self, p: Proposal):
        if p.votes.get('D03') == 'VETO':
            p.state = 'VETOED'; return  # binding, regardless of other votes
        approvals = [r for r, d in p.votes.items() if d == 'APPROVE']
        if p.votes.get('D03') == 'APPROVE' and len(approvals) >= self.QUORUM:
            p.state = f'APPROVED_FOR_{p.stage}'
        elif sum(d == 'REJECT' for d in p.votes.values()) > len(DEPARTMENTS) - self.QUORUM:
            p.state = 'REJECTED'

    def revoke(self, ident: Identity, proposal_id: str, reason: str):
        self.idp.check(ident, 'revoke')
        p = self.proposals[proposal_id]; p.state = 'REVOKED'
        self.log.append(ident, 'revoke', {'proposal_id': proposal_id, 'reason': reason})


# ------------------------------------------------------------------ pre-trade gate
def pre_trade_gate(ctx: dict) -> list[str]:
    """Fail-closed. Returns blocking codes; an empty list never happens in V3.2.2 (LIVE_DISABLED)."""
    codes = []
    if not ctx.get('market_data'):
        codes.append('NO_MARKET_DATA')
    if ctx.get('feed_age_seconds') is None or ctx['feed_age_seconds'] > ctx.get('max_feed_age_seconds', 5):
        codes.append('STALE_FEED')
    if ctx.get('broker_spec_status') != 'VERIFIED':
        codes.append('UNVERIFIED_BROKER')
    if ctx.get('budget_basis') not in ('MARGIN', 'NOTIONAL'):
        codes.append('UNKNOWN_BUDGET_BASIS')
    if ctx.get('backtest_verdict') != 'CANDIDATE_FOR_REVIEW':
        codes.append('FAILED_BACKTEST')
    if ctx.get('risk_decision') != 'APPROVE':
        codes.append('RISK_REJECT')
    if ctx.get('secrets_found', True):  # unknown scan result fails closed
        codes.append('SECURITY_REJECT')
    if not str(ctx.get('committee_state', '')).startswith('APPROVED_FOR_BROKER_DEMO'):
        codes.append('COMMITTEE_MISSING')
    if ctx.get('environment') == 'LIVE' or not LIVE_TRADING_ENABLED:
        codes.append('LIVE_DISABLED')
    return codes


# ------------------------------------------------------------------ secret scanner
SECRET_PATTERNS = [
    re.compile(r'(?i)(password|passwd|api[_-]?key|secret|token)\s*[:=]\s*["\']?[^\s"\']{6,}'),
    re.compile(r'-----BEGIN (RSA |EC )?PRIVATE KEY-----'),
    re.compile(r'(?i)mt5[_-]?(login|password)\s*[:=]\s*["\']?\d{5,}'),
    re.compile(r'AKIA[0-9A-Z]{16}'),
]
SCAN_EXT = {'.py', '.js', '.json', '.md', '.txt', '.html', '.env', '.ini', '.cfg', '.yaml', '.yml'}
# Third-party code and generated data are not the package's own files (a .venv inside the package made the
# scanner report 103 false positives in dateutil & co. on the owner's PC).
SKIP_DIRS = frozenset({'.venv', 'venv', 'site-packages', 'node_modules', '.git', '__pycache__', 'datos_reales', 'raw_bi5'})


def scan_secrets(root: Path, allow: tuple[str, ...] = ()) -> list[str]:
    hits = []
    for p in Path(root).rglob('*'):
        if not p.is_file() or p.suffix.lower() not in SCAN_EXT or any(a in str(p) for a in allow) \
                or SKIP_DIRS.intersection(p.relative_to(root).parts):
            continue
        text = p.read_text(encoding='utf-8', errors='ignore')
        for pat in SECRET_PATTERNS:
            for m in pat.finditer(text):
                hits.append(f'{p}:{m.group(0)[:40]}')
    return hits
