"""
统计：moving-block bootstrap CI、单边 p、自动块长、等价性检验(TOST)。
计划要求：负结果须用 TOST，不得把"CI 跨 0"包装成可发表结论。
"""
from __future__ import annotations
import numpy as np


def auto_block_length(x: np.ndarray) -> int:
    """轻量自动块长：基于一阶自相关的启发式，回退到 n^{1/3}。
    （生产版建议换 Politis-White 2004 的最优块长，此处为 pilot 近似。）"""
    n = len(x)
    if n < 8:
        return max(1, n // 2)
    x = x - x.mean()
    denom = (x * x).sum()
    rho1 = (x[:-1] * x[1:]).sum() / denom if denom > 0 else 0.0
    rho1 = float(np.clip(rho1, -0.99, 0.99))
    # 由 AR(1) 近似的相关长度 ~ 1/(1-|rho|)，与 n^{1/3} 取较大者
    corr_len = 1.0 / (1.0 - abs(rho1))
    return int(max(round(n ** (1 / 3)), round(corr_len)))


def moving_block_bootstrap_mean(d: np.ndarray, block: int | None = None,
                                B: int = 2000, seed: int = 0) -> np.ndarray:
    """对（配对差）序列 d 做 moving-block bootstrap，返回 B 个重采样均值。"""
    rng = np.random.default_rng(seed)
    n = len(d)
    if n == 0:
        return np.zeros(B)
    L = block or auto_block_length(d)
    L = max(1, min(L, n))
    n_blocks = int(np.ceil(n / L))
    starts_pool = np.arange(0, n - L + 1) if n - L + 1 > 0 else np.array([0])
    out = np.empty(B)
    for b in range(B):
        starts = rng.choice(starts_pool, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(s, min(s + L, n)) for s in starts])[:n]
        out[b] = d[idx].mean()
    return out


def diff_ci(ic_a: np.ndarray, ic_b: np.ndarray, block: int | None = None,
            B: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """配对差 (a-b) 的点估计、95%CI、单边 p(H0: 差<=0)。a=leaked, b=clean。"""
    n = min(len(ic_a), len(ic_b))
    d = ic_a[:n] - ic_b[:n]
    point = float(d.mean()) if n else 0.0
    boot = moving_block_bootstrap_mean(d, block=block, B=B, seed=seed)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p_one = float(np.mean(boot <= 0.0))               # 单边：差<=0 的重采样占比
    return dict(point=point, ci_low=float(lo), ci_high=float(hi),
                p_one_sided=p_one, n=int(n), block=int(block or auto_block_length(d)))


def tost_equivalence(ic_a: np.ndarray, ic_b: np.ndarray, delta: float,
                     block: int | None = None, B: int = 2000, seed: int = 0) -> dict:
    """等价性检验（TOST 的 bootstrap 版）：90%CI 完整落入 (-delta, +delta) 才主张'等价于无泄漏'。"""
    n = min(len(ic_a), len(ic_b))
    d = ic_a[:n] - ic_b[:n]
    boot = moving_block_bootstrap_mean(d, block=block, B=B, seed=seed)
    lo, hi = np.percentile(boot, [5, 95])             # TOST 用 90%CI
    equivalent = (lo > -delta) and (hi < delta)
    return dict(equivalent=bool(equivalent), ci90_low=float(lo), ci90_high=float(hi),
                delta=float(delta), n=int(n))


def mde_normal(n_eff: int, sd: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """正态近似下、给定有效样本量与序列标准差的最小可检出效应（单边）。"""
    from scipy.stats import norm
    if n_eff <= 1 or sd <= 0:
        return float("inf")
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    return float(z * sd / np.sqrt(n_eff))
