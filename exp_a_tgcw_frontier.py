"""
Exp A (P0, 攻 CRITICAL #2 旗舰格零功效): 旗舰 attention 检测器 RSR-TGC-w(读边权) 在
真实 13F 共持图上的可检测性 vs 密度。回答 reviewer"benchmark 在最有表达力的模型类上
是否只能靠稀疏化才获得功效"。对每稀疏度 q,5 model seeds ×(final/pit/3 null) 跑 TGC-w,
报 ΔL2、解析 MDE(n_eff,与 frontier ridge 同口径,可直接叠加)、DoD go-rate。
对照: frontier.json 的 real_ridge(线性检测器) MDE 随密度→1 升高; 本实验给出 attention 的真实曲线。
"""
import json, numpy as np, yaml
from scipy.stats import norm
from data import load_panel
from graph import build_l2a_graphs, sparsify, weight_permute_null
from models import rsr_walk_forward
from stats import moving_block_bootstrap_mean

ZP = norm.ppf(.95) + norm.ppf(.8)
def mde_series(d):
    d = np.asarray(d, float); n = len(d); dm = d - d.mean(); den = float((dm * dm).sum())
    rho = float((dm[:-1] * dm[1:]).sum() / den) if den > 0 else 0.0
    rho = float(np.clip(rho, -0.5, 0.95)); neff = max(1.0, n * (1 - rho) / (1 + rho))
    return float(ZP * d.std() / np.sqrt(neff))
def density(A):
    M = (A > 0).copy(); np.fill_diagonal(M, False); N = A.shape[0]
    return float(M.sum() / (N * (N - 1)))

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg); l2a = build_l2a_graphs(p); Af = l2a["final"]; Ap = l2a["pit"]
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; ep = cfg.get("rsr", {}).get("epochs", 40)
MODEL_SEEDS = [1, 2, 3, 4, 5]; NULL_SEEDS = [7, 11, 17]
QS = [0.0, 0.9, 0.97, 0.99]

def ic(adj_fn, sd):
    return rsr_walk_forward(p, adj_fn, tw, tf, epochs=ep, tgc=True, read_weights=True, seed=sd)[0]

print(f"[Exp A] RSR-TGC-w 真实共持 frontier | N={p.features.shape[1]} T={p.features.shape[0]} | {len(QS)}稀疏度×{len(MODEL_SEEDS)}seed")
rows = []
for q in QS:
    Afs = sparsify(Af, q) if q > 0 else Af
    Aps = [sparsify(a, q) if q > 0 else a for a in Ap]
    nulls = [weight_permute_null(Afs, s) for s in NULL_SEEDS]
    dl2_series, dl2_means, dod_los, hits = [], [], [], 0
    for sd in MODEL_SEEDS:
        icf = ic(lambda t: Afs, sd); icp = ic(lambda t: Aps[t], sd)
        n = min(len(icf), len(icp)); d = icf[:n] - icp[:n]
        dl2_series.append(d); dl2_means.append(float(d.mean()))
        icr = np.mean([ic((lambda g: (lambda t: g))(nulls[k]), sd) for k in range(len(NULL_SEEDS))], axis=0)
        m = min(len(icf), len(icr)); dd = icf[:m] - icr[:m]
        lo = float(np.percentile(moving_block_bootstrap_mean(dd, B=2000, seed=sd), 2.5))
        dod_los.append(lo)
        if lo > 0: hits += 1
    pooled = np.concatenate(dl2_series)
    row = dict(q=q, density=density(Afs), mde=mde_series(pooled),
               dl2_mean=float(np.mean(dl2_means)), dl2_sd=float(np.std(dl2_means)),
               dod_ci_lower=float(np.mean(dod_los)), go_hit_rate=hits / len(MODEL_SEEDS))
    rows.append(row)
    print(f"  q={q:.2f} density={row['density']:.3f} MDE={row['mde']:.4f} "
          f"ΔL2={row['dl2_mean']:+.4f}±{row['dl2_sd']:.4f} DoDlo={row['dod_ci_lower']:+.4f} go={row['go_hit_rate']:.1f}")
json.dump(dict(model="rsr-tgc-w(read_weights)", model_seeds=MODEL_SEEDS, null_seeds=NULL_SEEDS, rows=rows),
          open("exp_a_tgcw_frontier.json", "w"), indent=2, default=float)
mono = "下降(可稀疏化检出)" if rows[-1]["mde"] < rows[0]["mde"] else "上升/不降(稀疏化无助,与线性检测器相反)"
print(f"判读: attention MDE 随密度↓(稀疏化) 方向 = {mono}。已写 exp_a_tgcw_frontier.json")
