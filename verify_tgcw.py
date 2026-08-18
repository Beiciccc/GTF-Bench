"""
路A 核心修复:读边权 TGC 变体(read_weights=True)在真实完全共持图上的有效检验。
原 TGC 只用二值 mask→完全图上 graph-invariant、边权置换 null 退化(nondegeneracy=0);
读边权变体把标准化 log 边权加入 attention 打分→null 非退化→可真正检验该模态泄漏。
报:nondegeneracy_check(单种子) + 5模型种子×5null种子 ΔL2/DoD/go/p/实测MDE。复用缓存 Panel。
"""
import json, numpy as np, yaml
from scipy.stats import norm
from data import load_panel
from graph import build_l2a_graphs, weight_permute_null
from models import rsr_walk_forward
from stats import moving_block_bootstrap_mean

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg); l2a = build_l2a_graphs(p); A_final = l2a["final"]; A_pit = l2a["pit"]
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; ep = cfg.get("rsr", {}).get("epochs", 40)
MODEL_SEEDS = [1, 2, 3, 4, 5]; NULL_SEEDS = [7, 11, 17, 23, 29]
nulls = [weight_permute_null(A_final, s) for s in NULL_SEEDS]

def ic(adj_fn, sd):
    return rsr_walk_forward(p, adj_fn, tw, tf, epochs=ep, tgc=True, read_weights=True, seed=sd)[0]
def mb(d, sd): return moving_block_bootstrap_mean(d, B=2000, seed=sd)

# 非退化自检（单种子）：read-weight TGC 对 weight-permute null 的 ΔL2 应≠0
icf1 = ic(lambda t: A_final, 1); icr1 = ic(lambda t: nulls[0], 1)
nn1 = min(len(icf1), len(icr1)); nondeg = float((icf1[:nn1] - icr1[:nn1]).mean())

dl2a, dod_pts, dod_los, ps, p_dl2, hits, sds = [], [], [], [], [], 0, []
for sd in MODEL_SEEDS:
    icf = ic(lambda t: A_final, sd); icp = ic(lambda t: A_pit[t], sd)
    icr = np.mean([ic((lambda g: (lambda t: g))(nulls[k]), sd) for k in range(len(NULL_SEEDS))], axis=0)
    n = min(len(icf), len(icp), len(icr))
    dl2s = icf[:n] - icp[:n]; dl2a.append(float(dl2s.mean()))
    p_dl2.append(float(np.mean(mb(dl2s, sd) <= 0)))
    d = icf[:n] - icr[:n]; sds.append(float(d.std()))
    boot = mb(d, sd); lo = float(np.percentile(boot, 2.5))
    dod_pts.append(float(d.mean())); dod_los.append(lo); ps.append(float(np.mean(boot <= 0)))
    if lo > 0: hits += 1
mde = float((norm.ppf(.95) + norm.ppf(.8)) * np.mean(sds) / np.sqrt(max(1, n)))
cell = dict(model="rsr-tgc-w", dL2a_mean=float(np.mean(dl2a)), dL2a_sd=float(np.std(dl2a)),
            dod_point=float(np.mean(dod_pts)), dod_ci_lower=float(np.mean(dod_los)),
            p_dod_onesided=float(np.mean(ps)), p_dl2_onesided=float(np.mean(p_dl2)),
            go_hit_rate=hits / len(MODEL_SEEDS), empirical_mde=mde, nondegeneracy_check=nondeg)
print(f"[读边权 TGC] nondegeneracy_check(单种子)={nondeg:+.5f} (>0=非退化,null 有功效)")
print(f"  ΔL2={cell['dL2a_mean']:+.4f}±{cell['dL2a_sd']:.4f}  DoD点={cell['dod_point']:+.4f}  DoD CI下界={cell['dod_ci_lower']:+.4f}")
print(f"  go={cell['go_hit_rate']:.1f}  dod_p={cell['p_dod_onesided']:.3f}  dl2_p={cell['p_dl2_onesided']:.3f}  实测MDE={mde:.4f}")
json.dump(dict(modality="co-holding", model="rsr-tgc-w(read_weights)", model_seeds=MODEL_SEEDS,
               null_seeds=NULL_SEEDS, cell=cell), open("verify_tgcw.json", "w"), indent=2, default=float)
print("已写 verify_tgcw.json")
