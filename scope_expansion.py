"""
Scope 强化：在第二种、更强的动态泄漏图——收益相关性图——上重测泄漏 vs 稳定性。
  - leaked  = 全样本 |corr| 图（字面用了未来收益，强泄漏向量），稀疏化保留 top-10% 边。
  - PIT     = 每月用 trailing-36mo |corr| 图（只用过去），同样稀疏化。
  - 单因子切换 ΔL2a + degree-preserved null floor，跑 ridge / RSR-1hop / RSR-TGC。
关键判读：连"全样本相关性图"这种强泄漏都 ΔL2a ≤ null floor → "稳定性非泄漏"结论铁；
          若 ΔL2a > null floor → 泄漏依赖图类型（相关性图会被吃，共持图不会）。
复用缓存 Panel（N=417, 164 月），无需新数据。
"""
import numpy as np, yaml, json
from data import load_panel
from graph import corr_adj, sparsify, degree_preserved_rewire
from models import walk_forward_ic, rsr_walk_forward
from stats import diff_ci

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg)
R = p.returns
T, N = R.shape
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]
ep = cfg.get("rsr", {}).get("epochs", 40)
WIN = 36; Q = 0.9   # 滚动窗 36 月；稀疏保留 top-10% 边

print(f"构建相关性图 (N={N}, T={T}, trailing={WIN}mo, sparsify q={Q})...")
A_final_corr = sparsify(corr_adj(R), Q)                         # 全样本=泄漏
_pit_cache = {}
def pit_corr(t):
    if t not in _pit_cache:
        lo = max(0, t - WIN)
        _pit_cache[t] = sparsify(corr_adj(R[lo:t]), Q) if (t - lo) >= 12 else np.zeros((N, N))
    return _pit_cache[t]
for t in range(T):  # 预热缓存
    pit_corr(t)
rew_corr = degree_preserved_rewire(A_final_corr, seed=7)
dens = float((A_final_corr > 0).sum()) / (N * (N - 1))
print(f"泄漏图密度={dens*100:.1f}%；开始三模型 3-way...\n")

def run(model, adj_fn):
    if model == "ridge":
        return walk_forward_ic(p, adj_fn, tw, tf, 1.0)[0]
    return rsr_walk_forward(p, adj_fn, tw, tf, epochs=ep, tgc=(model == "rsr-tgc"), seed=1)[0]

print(f"{'模型':>10} {'ΔL2a点':>9} {'ΔL2a CI':>22} {'p':>6} {'null点':>9} {'null CI上':>10} {'>null?':>7}")
rows = []
for model in ["ridge", "rsr-1hop", "rsr-tgc"]:
    icf = run(model, lambda t: A_final_corr)
    icp = run(model, lambda t: pit_corr(t))
    icr = run(model, lambda t: rew_corr)
    d = diff_ci(icf, icp, B=2000, seed=1)
    nf = diff_ci(icr, icp, B=2000, seed=2)
    exceeds = d["point"] > nf["ci_high"]
    print(f"{model:>10} {d['point']:>+9.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}] "
          f"{d['p_one_sided']:>6.3f} {nf['point']:>+9.4f} {nf['ci_high']:>+10.4f} {str(exceeds):>7}")
    rows.append(dict(modality="correlation", model=model, dL2a=d["point"],
                     dL2a_ci=[d["ci_low"], d["ci_high"]], p=d["p_one_sided"],
                     null_point=nf["point"], null_cihi=nf["ci_high"], exceeds_null=bool(exceeds)))

json.dump(dict(window=WIN, sparsify_q=Q, density=dens, rows=rows),
          open("scope_expansion.json", "w"), indent=2, default=float)
print("\n判读：所有模型 >null?=False → '稳定性非泄漏'在更强的相关性泄漏图上依然成立（scope 大幅强化）；")
print("      若 rsr-tgc >null?=True → 相关性图会被激进模型吃到真泄漏（条件性结论）。已写 scope_expansion.json")
