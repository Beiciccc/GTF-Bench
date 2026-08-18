"""
图构建：co-holding（L2a）与 ontology（L2b），G_pit vs G_final，以及 null 对照图。

单因子切换的唯一变量 = 图的时间对齐：
  - G_pit  : 每期用"按 filing date 已可获得"的持仓构造的共持图（时点动态）。
  - G_final: 用末期快照持仓构造的单张共持图，回填到所有期（末期快照泄漏）。
L2b ontology 为静态图，pit 与 final 用同一张 → ΔL2b 应恒为 0。
"""
from __future__ import annotations
import numpy as np
import networkx as nx


def coholding_adj(holder_stock: np.ndarray) -> np.ndarray:
    """[H, N] holder×stock -> [N, N] 共持邻接（被同一批机构持有的股票相连）。"""
    C = holder_stock.T @ holder_stock          # [N, N] 共同 holder 计数
    np.fill_diagonal(C, 0.0)
    return C.astype(float)


def normalize_adj(A: np.ndarray) -> np.ndarray:
    """对称归一化 Â = D^{-1/2}(A+I)D^{-1/2}（GCN 传播算子）。"""
    A = A + np.eye(A.shape[0])
    d = A.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.clip(d, 1e-8, None))
    return (A * dinv[:, None]) * dinv[None, :]


def build_l2a_graphs(panel) -> dict:
    """返回 L2a 的 pit（list of [N,N]）与 final（[N,N]）原始邻接。
    真实数据路径：若 panel 已带预计算邻接 A_pit/A_final，直接采用。"""
    if getattr(panel, "A_pit", None) is not None and getattr(panel, "A_final", None) is not None:
        return {"pit": panel.A_pit, "final": panel.A_final}
    A_pit = [coholding_adj(S) for S in panel.holder_stock_pit]
    A_final = coholding_adj(panel.holder_stock_final)
    return {"pit": A_pit, "final": A_final}


def build_l2b_graphs(panel) -> dict:
    """L2b 静态本体图：pit 每期与 final 同图（演示 static≠leaky）。"""
    A = panel.ontology.copy()
    T = panel.returns.shape[0]
    return {"pit": [A for _ in range(T)], "final": A}


def degree_preserved_rewire(A: np.ndarray, seed: int = 0, n_swaps: int | None = None) -> np.ndarray:
    """null floor 图（破坏信息但保留连接密度）。优先度保持重连；稠密图(真实共持近完全图)
    重连不可行时，回退到节点标签置换（保留拓扑/密度/度序，打乱节点-股票对齐）。"""
    w = np.median(A[A > 0]) if (A > 0).any() else 1.0
    thr = np.quantile(A[A > 0], 0.5) if (A > 0).any() else 0.0
    G = nx.from_numpy_array((A > thr).astype(int))
    G.remove_edges_from(nx.selfloop_edges(G))
    m = G.number_of_edges()
    if m >= 2:
        ns = n_swaps or min(2 * m, 2000)
        try:
            nx.double_edge_swap(G, nswap=ns, max_tries=10 * ns, seed=seed)
            return nx.to_numpy_array(G, nodelist=range(A.shape[0])) * w
        except nx.NetworkXException:
            pass  # 稠密图重连失败 → 回退
    rng = np.random.default_rng(seed)
    perm = rng.permutation(A.shape[0])
    return A[np.ix_(perm, perm)]


def weight_permute_null(A: np.ndarray, seed: int = 0) -> np.ndarray:
    """非退化 null：打乱上三角边权后对称化。破坏节点-关系对应但**不是**节点重标，
    故在稠密图上对 permutation-equivariant 的图注意力非不变(修复 reviewer 指出的退化 null)。
    保持边权分布与密度。"""
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    iu = np.triu_indices(n, k=1)
    w = A[iu].copy(); rng.shuffle(w)
    R = np.zeros_like(A); R[iu] = w
    return R + R.T


def corr_adj(R_rows: np.ndarray) -> np.ndarray:
    """从收益窗口 [w, N] 构造 |corr| 邻接 [N,N]（pairwise，NaN 容忍）。
    全样本窗口=泄漏图（用了未来收益）；滚动窗=PIT 图。这是比共持图更强的动态泄漏向量。"""
    import pandas as pd
    C = pd.DataFrame(R_rows).corr().abs().values
    C = np.nan_to_num(C)
    np.fill_diagonal(C, 0.0)
    return C


def sparsify(A: np.ndarray, q: float) -> np.ndarray:
    """稀疏化：只保留权重 ≥ 正权重 q-分位的边，其余置 0（q=0 即原图）。
    用于检验"稳定性 vs 泄漏"结论是否依赖稠密图（稀疏图下节点置换≠不变）。"""
    if q <= 0:
        return A
    pos = A[A > 0]
    if pos.size == 0:
        return A
    thr = np.quantile(pos, q)
    return np.where(A >= thr, A, 0.0)


def edge_set(A: np.ndarray, q: float = 0.9) -> set[tuple[int, int]]:
    """取邻接上分位阈以上的无向边集合。"""
    if not (A > 0).any():
        return set()
    thr = np.quantile(A[A > 0], q)
    iu = np.triu_indices_from(A, k=1)
    mask = A[iu] >= thr
    return set(zip(iu[0][mask].tolist(), iu[1][mask].tolist()))
