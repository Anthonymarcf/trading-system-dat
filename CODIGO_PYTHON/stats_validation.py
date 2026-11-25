"""Statistical validation for OOS trade samples. RESEARCH ONLY.

Implements what V3.2.2 section 10 requires before any ranking:
- Probabilistic and Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2012/2014) with the number
  of trials taken from the research registry (controls selection over many tries);
- moving-block bootstrap CI of mean R (serial dependence);
- CVaR (expected shortfall) of R, bootstrap max drawdown in R and probability of a ruin threshold;
- a verdict that defaults to NO_TRADE unless every pre-declared threshold passes.

Thresholds are the exploratory targets of the V3.2.1 prompt and are NOT guarantees.
"""
from __future__ import annotations
import math
from statistics import NormalDist

import numpy as np

N = NormalDist()
EULER = 0.5772156649015329
TARGETS = {'min_oos_trades': 200, 'min_profit_factor': 1.30, 'min_expectancy_R': 0.10,
           'min_dsr': 0.95, 'ci_lower_mean_R_gt': 0.0}


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if len(x) < 2 or np.std(x, ddof=1) == 0:
        return float('nan')
    return float(np.mean(x) / np.std(x, ddof=1))


def _moments(x):
    x = np.asarray(x, float); m = x.mean(); s = x.std(ddof=0)
    if s == 0:
        return 0.0, 3.0
    z = (x - m) / s
    return float((z ** 3).mean()), float((z ** 4).mean())


def probabilistic_sharpe(x, sr_benchmark: float = 0.0) -> float:
    """P(true per-trade SR > benchmark) given sample length, skew and kurtosis."""
    x = np.asarray(x, float); n = len(x); sr = sharpe(x)
    if n < 3 or not math.isfinite(sr):
        return float('nan')
    g3, g4 = _moments(x)
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return N.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom)


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """Expected maximum SR among n independent trials with true SR = 0 (False Strategy Theorem)."""
    if n_trials <= 1:
        return 0.0
    a = N.inv_cdf(1 - 1 / n_trials); b = N.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(max(var_trial_sr, 0.0)) * ((1 - EULER) * a + EULER * b)


def deflated_sharpe(x, n_trials: int, trial_srs=None) -> float:
    """DSR = PSR against the expected best-of-n_trials SR under the null."""
    x = np.asarray(x, float)
    if trial_srs is not None and len(trial_srs) > 1:
        v = float(np.var(np.asarray(trial_srs, float), ddof=1))
    else:  # conservative fallback: sampling variance of SR for this sample length
        v = 1.0 / max(len(x) - 1, 1)
    return probabilistic_sharpe(x, expected_max_sharpe(max(int(n_trials), 1), v))


def block_bootstrap_mean_ci(x, block: int = 10, reps: int = 2000, alpha: float = .05, seed: int = 42):
    x = np.asarray(x, float); n = len(x)
    if n < 2 * block:
        return None
    rng = np.random.default_rng(seed); k = math.ceil(n / block); means = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, n - block + 1, k)
        means[r] = np.concatenate([x[s:s + block] for s in starts])[:n].mean()
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def cvar(x, level: float = .95) -> float | None:
    x = np.sort(np.asarray(x, float))
    if len(x) == 0:
        return None
    k = max(1, int(math.floor((1 - level) * len(x))))
    return float(x[:k].mean())


def max_drawdown_R(x) -> float:
    eq = np.r_[0.0, np.cumsum(np.asarray(x, float))]
    return float((eq - np.maximum.accumulate(eq)).min())


def ruin_probability(x, ruin_R: float = -20.0, block: int = 10, reps: int = 2000, seed: int = 7):
    """Share of block-bootstrap paths whose drawdown reaches ruin_R (e.g. -20R = 20 full stops)."""
    x = np.asarray(x, float); n = len(x)
    if n < 2 * block:
        return None
    rng = np.random.default_rng(seed); k = math.ceil(n / block); hits = 0
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, k)
        hits += max_drawdown_R(np.concatenate([x[s:s + block] for s in starts])[:n]) <= ruin_R
    return hits / reps


def evaluate(R, n_trials: int, trial_srs=None, targets=TARGETS) -> dict:
    """Full OOS evaluation of per-trade R multiples (net of costs). Verdict defaults to NO_TRADE."""
    R = np.asarray(R, float); n = len(R)
    pos = R[R > 0].sum(); neg = -R[R < 0].sum()
    rep = {'n_trades': n, 'n_trials': int(n_trials),
           'expectancy_R': float(R.mean()) if n else None,
           'profit_factor': float(pos / neg) if neg > 0 else None,
           'win_rate': float((R > 0).mean()) if n else None,
           'sharpe_per_trade': sharpe(R) if n > 1 else None,
           'psr_vs_0': probabilistic_sharpe(R) if n > 2 else None,
           'dsr': deflated_sharpe(R, n_trials, trial_srs) if n > 2 else None,
           'ci95_mean_R_block_bootstrap': block_bootstrap_mean_ci(R),
           'cvar95_R': cvar(R), 'max_drawdown_R': max_drawdown_R(R) if n else None,
           'p_ruin_minus20R': ruin_probability(R), 'targets': dict(targets)}
    fails = []
    if n < targets['min_oos_trades']:
        fails.append('INSUFFICIENT_SAMPLE')
    if rep['profit_factor'] is None or rep['profit_factor'] < targets['min_profit_factor']:
        fails.append('PF_BELOW_TARGET')
    if rep['expectancy_R'] is None or rep['expectancy_R'] <= targets['min_expectancy_R']:
        fails.append('EXPECTANCY_BELOW_TARGET')
    if rep['dsr'] is None or not math.isfinite(rep['dsr']) or rep['dsr'] < targets['min_dsr']:
        fails.append('DSR_BELOW_TARGET')
    ci = rep['ci95_mean_R_block_bootstrap']
    if ci is None or ci[0] <= targets['ci_lower_mean_R_gt']:
        fails.append('CI_INCLUDES_ZERO')
    rep['fails'] = fails
    rep['verdict'] = 'CANDIDATE_FOR_REVIEW' if not fails else ('NO_DATA_NO_TRADE' if n == 0 else 'NO_EDGE_NO_TRADE')
    return rep


def pbo_cscv(M, n_blocks: int = 8) -> float | None:
    """Probability of Backtest Overfitting by Combinatorially Symmetric Cross-Validation
    (Bailey, Borwein, Lopez de Prado & Zhu, 2017). M: T x N matrix (rows = time periods, e.g. days;
    columns = parameter combinations) of net returns in R. For every split of the row blocks into equal
    halves, the best in-sample column is ranked out-of-sample; PBO = share of splits where that column
    falls at or below the OOS median. Needs N >= 2 and at least n_blocks rows."""
    from itertools import combinations
    M = np.asarray(M, float)
    if M.ndim != 2 or M.shape[1] < 2 or M.shape[0] < n_blocks or n_blocks % 2:
        return None
    blocks = np.array_split(np.arange(M.shape[0]), n_blocks)
    lam = []
    for ins in combinations(range(n_blocks), n_blocks // 2):
        i_idx = np.concatenate([blocks[b] for b in ins])
        o_idx = np.concatenate([blocks[b] for b in range(n_blocks) if b not in ins])
        is_perf = M[i_idx].mean(0); oos_perf = M[o_idx].mean(0)
        best = int(np.argmax(is_perf))
        rank = (oos_perf < oos_perf[best]).sum() + 0.5 * ((oos_perf == oos_perf[best]).sum() - 1) + 1
        w = rank / (M.shape[1] + 1)
        lam.append(math.log(w / (1 - w)))
    return float(np.mean(np.asarray(lam) <= 0))
