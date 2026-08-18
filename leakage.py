r"""
泄漏门控检验：
  G2 存在性检验：差集边 ΔE = E_final \ E_pit 的"未来才生效的边"两端，
     其未来收益相关性是否系统性高于已生效边 E_pit —— 这是独立于性能差值的
     直接证据，把 ΔL2_solo 从"切换后性能掉了"升级为"图里确实藏着未来收益结构"。
  G3 图可测性：leaked 图相对 no-graph 是否有显著 IC 增益；若连 leaked 图都
     测不出增益，则该股票池对 ΔL2 无统计功效，应排除。
"""
from __future__ import annotations
import numpy as np
from graph import edge_set


def _future_corr_of_edges(labels: np.ndarray, edges) -> np.ndarray:
    """对每条边 (i,j) 计算未来收益序列在时间维上的相关性，返回 |corr| 数组。"""
    valid = ~np.isnan(labels).any(axis=1)
    Y = labels[valid]                                  # [T', N]
    if Y.shape[0] < 3 or not edges:
        return np.array([])
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-8)
    out = []
    for (i, j) in edges:
        c = float(np.mean(Ys[:, i] * Ys[:, j]))        # 标准化后的时间维相关
        out.append(abs(c))
    return np.array(out)


def _dyadic_cluster_boot(corr_dE, ij_dE, corr_pit, ij_pit, n_nodes, B, rng):
    """node-clustered (dyadic) bootstrap：每次重采样 n_nodes 个节点(有放回)，
    每条边 (i,j) 的权重 = count[i]*count[j]，加权均值之差。共享同一节点的边因此同进同出，
    正确反映共持图中'同机构/同股票边强相关'的依赖结构(i.i.d. 边 bootstrap 会人为收紧区间)。"""
    iD, jD = ij_dE[:, 0], ij_dE[:, 1]
    iP, jP = ij_pit[:, 0], ij_pit[:, 1]
    out = np.empty(B)
    for b in range(B):
        cnt = np.bincount(rng.integers(0, n_nodes, n_nodes), minlength=n_nodes).astype(float)
        wD = cnt[iD] * cnt[jD]; wP = cnt[iP] * cnt[jP]
        sD, sP = wD.sum(), wP.sum()
        out[b] = (np.dot(wD, corr_dE) / sD if sD > 0 else np.nan) - \
                 (np.dot(wP, corr_pit) / sP if sP > 0 else np.nan)
    return out[~np.isnan(out)]


def existence_test(panel, l2a_graphs: dict, q: float = 0.9,
                   B: int = 2000, seed: int = 0, cluster: str = "iid") -> dict:
    """G2：ΔE 边 vs E_pit 边的未来收益相关性差异 + bootstrap CI。
    cluster='iid'  : 边级 i.i.d. bootstrap（低估依赖，anticonservative）；
    cluster='node' : node-clustered dyadic bootstrap（按节点重采样，反映边间依赖）。"""
    A_pit_mean = np.mean(np.stack(l2a_graphs["pit"]), axis=0)
    pit_edges = list(edge_set(A_pit_mean, q=q))
    final_edges = set(edge_set(l2a_graphs["final"], q=q))
    delta_edges = list(final_edges - set(pit_edges))   # 未来才生效的边

    corr_dE = _future_corr_of_edges(panel.labels, delta_edges)
    corr_pit = _future_corr_of_edges(panel.labels, pit_edges)
    if corr_dE.size == 0 or corr_pit.size == 0:
        return dict(passed=False, reason="ΔE 或 E_pit 边集为空", diff=0.0,
                    n_delta=len(delta_edges), n_pit=len(pit_edges))
    diff = float(corr_dE.mean() - corr_pit.mean())
    rng = np.random.default_rng(seed)
    if cluster == "node":
        n_nodes = panel.labels.shape[1]
        ij_dE = np.array(delta_edges, dtype=int); ij_pit = np.array(pit_edges, dtype=int)
        boot = _dyadic_cluster_boot(corr_dE, ij_dE, corr_pit, ij_pit, n_nodes, B, rng)
    else:
        boot = np.array([
            rng.choice(corr_dE, corr_dE.size, replace=True).mean()
            - rng.choice(corr_pit, corr_pit.size, replace=True).mean()
            for _ in range(B)
        ])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_one = float(np.mean(boot <= 0))                  # 单边 p：diff≤0 的比例
    return dict(passed=bool(lo > 0), diff=diff, ci_low=float(lo), ci_high=float(hi),
                p_onesided=p_one, cluster=cluster,
                mean_delta=float(corr_dE.mean()), mean_pit=float(corr_pit.mean()),
                n_delta=len(delta_edges), n_pit=len(pit_edges))


def measurability_test(ic_final_graph: np.ndarray, ic_nograph: np.ndarray) -> dict:
    """G3：leaked 图是否相对 no-graph 有可测 IC 增益。"""
    gain = float(np.mean(ic_final_graph) - np.mean(ic_nograph))
    return dict(passed=bool(gain > 0),
                ic_graph=float(np.mean(ic_final_graph)),
                ic_nograph=float(np.mean(ic_nograph)), gain=gain)
