"""
合成数据生成器 —— GTF-Bench Pilot 的"自带单元测试"。

设计目标：构造一个**已知 ground-truth** 的合成世界，使整套泄漏检测装置可被验证：
  - L2a（统计派生图，13F 共持）：leak_strength 高时，末期快照图 G_final 按"未来划分"
    P_future 分组，而时点图 G_pit 按"过去划分"P_past 分组；标签按 P_future comove。
    图传播 Z=Â·X 本质是"在邻居间对噪声特征去噪"——只有按 P_future 分组的 G_final 能正确
    去噪未来信号 → ΔL2a_solo>0（GO）。leak=0 时 G_final≡G_pit → ΔL2a≈0（NO-GO）。
  - L2b（本体/语义图）：静态图，pit≡final → ΔL2b≡0（static≠leaky）。

机制（单调旋钮 leak_strength∈[0,1]）：
  * P_past[i], P_future[i]：两套**独立**的固定聚类划分。
  * 当期收益 r[t]（造动量/波动特征 + 决定 G_pit 共持）按 P_past comove。
  * 关键预测特征 x0[t,i] = 未来聚类信号 g[t,P_future[i]] + 大噪声（单股弱、簇均值强）。
  * 标签 y[t,i] = g[t,P_future[i]] + 小噪声 → 与 x0 共享未来簇信号。
  * G_final 的分组划分 P_final[i] = P_future[i] 以概率 leak_strength，否则 = P_past[i]。
  => leak 高时 G_final 按 P_future 分组 → 传播去噪 x0 → 预测 y 的 IC 升高 = 泄漏。
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Panel:
    dates: np.ndarray
    tickers: np.ndarray
    returns: np.ndarray              # [T, N] 当期收益（造特征/共持）
    features: np.ndarray             # [T, N, 3] = [noisy_future_signal, mom1, vol6]
    labels: np.ndarray               # [T, N] 未来收益；最后一期 nan
    holder_stock_pit: list           # 长度 T，每个 [H, N]（PIT 持仓，按 P_past 分组）
    holder_stock_final: np.ndarray   # [H, N]（末期快照，按 P_final 分组）
    ontology: np.ndarray             # [N, N] 静态本体图（L2b）
    # 真实数据路径用：预计算的共持邻接（若非 None，build_l2a_graphs 直接采用，跳过 holder_stock）
    A_pit: list = None               # 长度 T，每个 [N,N]（按 filing 可获得性的时点共持图）
    A_final: np.ndarray = None       # [N,N]（末期快照共持图）
    cusip2ticker: dict = None        # CUSIP->ticker（OpenFIGI 解析，价格 join 用）
    meta: dict = field(default_factory=dict)


def _holdings(partition, focus, rng, flip=0.04):
    """[N] 划分 + [H] holder 聚焦簇 -> [H, N] 0/1 持仓（含翻转噪声）。"""
    S = (focus[:, None] == partition[None, :]).astype(float)
    mask = rng.random(S.shape) < flip
    return np.where(mask, 1.0 - S, S)


def generate_panel(
    n_stocks: int = 150,
    n_periods: int = 96,
    n_clusters: int = 8,
    n_holders: int = 60,
    filing_lag: int = 1,
    leak_strength: float = 0.6,
    sigma_signal: float = 1.0,       # 未来簇信号强度
    sigma_x_idio: float = 5.0,       # 特征噪声（大 → 单股弱、需图去噪）
    sigma_y_idio: float = 0.5,       # 标签噪声
    sigma_ret: float = 0.03,
    seed: int = 0,
) -> Panel:
    rng = np.random.default_rng(seed)
    N, T, K, H = n_stocks, n_periods, n_clusters, n_holders

    P_past = rng.integers(0, K, size=N)
    P_future = rng.integers(0, K, size=N)
    loading = rng.uniform(0.6, 1.4, size=N)

    # G_final 的分组：逐股以 leak_strength 取 P_future，否则 P_past
    use_future = rng.random(N) < leak_strength
    P_final = np.where(use_future, P_future, P_past)

    # 未来簇信号 g[t,k]（驱动标签与关键特征 x0）
    g = rng.normal(0, sigma_signal, size=(T, K))
    # 当期簇信号 h[t,k]（驱动当期收益 → 动量/波动特征、PIT 共持）
    h = rng.normal(0, sigma_ret * 1.3, size=(T, K))

    returns = np.empty((T, N))
    for t in range(T):
        returns[t] = h[t, P_past] * loading + rng.normal(0, sigma_ret, size=N)

    labels = np.full((T, N), np.nan)
    for t in range(T - 1):
        labels[t] = g[t, P_future] * loading + rng.normal(0, sigma_y_idio, size=N)

    features = np.zeros((T, N, 3))
    for t in range(T):
        # x0：未来簇信号的"噪声观测"（在 t 可获得，预测 y[t]）；簇内均值才强
        features[t, :, 0] = g[t, P_future] * loading + rng.normal(0, sigma_x_idio, size=N)
        features[t, :, 1] = returns[t - 1] if t >= 1 else 0.0
        features[t, :, 2] = returns[max(0, t - 6):t].std(axis=0) if t >= 2 else 0.0

    # 持仓：PIT 按 P_past（含 filing_lag 额外噪声），末期按 P_final
    focus_pit = rng.integers(0, K, size=H)
    focus_final = rng.integers(0, K, size=H)
    pit_flip = 0.04 + 0.01 * filing_lag
    holder_stock_pit = [_holdings(P_past, focus_pit, rng, flip=pit_flip) for _ in range(T)]
    holder_stock_final = _holdings(P_final, focus_final, rng, flip=0.04)

    # 静态本体图（L2b）：按 P_past 同组，pit 与 final 共用（恒定）
    onto = (P_past[:, None] == P_past[None, :]).astype(float)
    np.fill_diagonal(onto, 0.0)

    return Panel(
        dates=np.arange(T),
        tickers=np.array([f"S{i:03d}" for i in range(N)]),
        returns=returns, features=features, labels=labels,
        holder_stock_pit=holder_stock_pit, holder_stock_final=holder_stock_final,
        ontology=onto,
        meta=dict(n_stocks=N, n_periods=T, n_clusters=K, n_holders=H,
                  filing_lag=filing_lag, leak_strength=leak_strength,
                  P_past=P_past, P_future=P_future, P_final=P_final, seed=seed),
    )
