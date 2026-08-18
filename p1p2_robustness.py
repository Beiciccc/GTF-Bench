"""
P1/P2 稳健性补充(快,ridge+numpy,复用缓存 Panel):
  P1-3 共持图网络统计:逐月密度/平均度/边权分布/连通分量;并测密度是否随 universe(top-N)收缩——
       判定 density=1.0 是否为 top-N 选择 artifact。
  P1-4 ΔL2 抵消假设的 degree 分层检验:按末期共持度数分高/低半,各跑 ridge ΔL2(final vs pit);
       若一阶抵消成立,两半 ΔL2 都应≈0、不随 degree 单调。
  P1-6 常数预测置 0 vs pairwise 删除:在最稀疏层(q=0.99)对照 ridge ΔL2。
"""
import json, numpy as np, yaml, types
import networkx as nx
from data import load_panel
from graph import build_l2a_graphs, sparsify
from models import walk_forward_ic

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg)
l2a = build_l2a_graphs(p); A_final = l2a["final"]; A_pit = l2a["pit"]
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; N = A_final.shape[0]
out = {}

# ---------- P1-3 图统计 ----------
def gstats(A):
    M = (A > 0).astype(float); np.fill_diagonal(M, 0)
    deg = M.sum(1); dens = float(M.sum() / (N * (N - 1)))
    w = A[np.triu_indices(N, 1)]; w = w[w > 0]
    G = nx.from_numpy_array(M); ncc = nx.number_connected_components(G)
    return dict(density=dens, mean_degree=float(deg.mean()), max_degree=float(deg.max()),
                n_components=int(ncc), w_p50=float(np.percentile(w, 50)) if w.size else 0.0,
                w_p90=float(np.percentile(w, 90)) if w.size else 0.0, w_max=float(w.max()) if w.size else 0.0)
ts = [i for i in (12, len(A_pit)//2, len(A_pit)-1)]
out["graph_stats"] = dict(final=gstats(A_final),
                          pit_samples={int(t): gstats(A_pit[t]) for t in ts})
# 密度 vs universe 大小:按末期度数取 top-N' 子集,看密度是否仍≈1
deg_final = ((A_final > 0).sum(1))
order = np.argsort(-deg_final)
out["density_vs_N"] = {}
for Np in [100, 200, 300, N]:
    idx = np.sort(order[:Np]); sub = A_final[np.ix_(idx, idx)]
    M = (sub > 0).astype(float); np.fill_diagonal(M, 0)
    out["density_vs_N"][Np] = float(M.sum() / (Np * (Np - 1)))
print("[P1-3] final 图:", out["graph_stats"]["final"])
print("[P1-3] density vs N(top-N by degree):", {k: round(v, 3) for k, v in out["density_vs_N"].items()})

# ---------- helpers:子集 panel + ΔL2(ridge) ----------
def subpanel(idx):
    return types.SimpleNamespace(features=p.features[:, idx, :], labels=p.labels[:, idx])
def dl2_ridge(panel, Af, Apit_list, idx=None, q=None, nan_policy="zero"):
    if idx is not None:
        Af = Af[np.ix_(idx, idx)]; Apit_list = [A[np.ix_(idx, idx)] for A in Apit_list]
    if q is not None:
        Af = sparsify(Af, q); Apit_list = [sparsify(A, q) for A in Apit_list]
    icf = walk_forward_ic(panel, lambda t: Af, tw, tf, 1.0, nan_policy=nan_policy)[0]
    icp = walk_forward_ic(panel, lambda t: Apit_list[t], tw, tf, 1.0, nan_policy=nan_policy)[0]
    n = min(len(icf), len(icp)); return float((icf[:n] - icp[:n]).mean()), n

# ---------- P1-4 degree 分层（用加权度数:完全图上二值度数全相等,须用共持权重总和） ----------
deg_final = A_final.sum(1)
med = np.median(deg_final)
hi = np.where(deg_final >= med)[0]; lo = np.where(deg_final < med)[0]
dl2_hi, _ = dl2_ridge(subpanel(hi), A_final, A_pit, idx=hi)
dl2_lo, _ = dl2_ridge(subpanel(lo), A_final, A_pit, idx=lo)
out["degree_stratified"] = dict(median_degree=float(med), n_hi=int(len(hi)), n_lo=int(len(lo)),
                                dl2_high_degree=dl2_hi, dl2_low_degree=dl2_lo)
print(f"[P1-4] degree 分层 ΔL2: high={dl2_hi:+.4f}(n={len(hi)})  low={dl2_lo:+.4f}(n={len(lo)})  "
      f"(若抵消成立两者都应≈0、不随 degree 单调)")

# ---------- P1-6 置0 vs pairwise 删除 @ q=0.99 ----------
dl2_zero, n0 = dl2_ridge(p, A_final, A_pit, q=0.99, nan_policy="zero")
dl2_drop, n1 = dl2_ridge(p, A_final, A_pit, q=0.99, nan_policy="drop")
out["constant_pred"] = dict(q=0.99, dl2_zerofill=dl2_zero, dl2_pairwise_delete=dl2_drop,
                            n_periods_zero=n0, n_periods_drop=n1)
print(f"[P1-6] q=0.99: ΔL2 置0={dl2_zero:+.4f}(n={n0})  pairwise删除={dl2_drop:+.4f}(n={n1})  "
      f"diff={dl2_drop-dl2_zero:+.4f}")

topn = (cfg.get("real", {}).get("universe_topn") or cfg.get("data", {}).get("universe_topn") or 500)
out["coverage_filter"] = dict(universe_topn=int(topn), kept=N, dropped=int(topn) - N)
print(f"[P1-11] coverage filter: top-{topn} universe → 保留 {N} (丢弃 {int(topn)-N} 只,覆盖率<60%)")
json.dump(out, open("p1p2_robustness.json", "w"), indent=2, default=float)
print("已写 p1p2_robustness.json")
