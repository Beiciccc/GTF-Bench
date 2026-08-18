"""
P0-1：existence test(leakage source 真实性)的依赖稳健化。
唯一正面主张 'snapshot-only 边更预示未来收益' 原用边级 i.i.d. bootstrap(低估依赖)。
此处在真实共持图上用 node-clustered (dyadic) bootstrap 重做并与 i.i.d. 对比:
若 +0.039 在节点聚类下仍 CI>0 → 'source is real' 站得住;若跨零 → 降为 'suggestive'。
复用缓存 Panel(真实 A_pit/A_final, N=417,164月),无模型训练。
"""
import json, numpy as np, yaml
from data import load_panel
from graph import build_l2a_graphs
from leakage import existence_test

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg)
l2a = build_l2a_graphs(p)
q = cfg.get("graph", {}).get("edge_q", 0.9)
B = 5000

out = {}
for mode in ["iid", "node"]:
    r = existence_test(p, l2a, q=q, B=B, seed=3, cluster=mode)
    out[mode] = r
    tag = "i.i.d. edge" if mode == "iid" else "node-clustered (dyadic)"
    print(f"[{tag:>24} bootstrap, B={B}] diff={r['diff']:+.4f}  "
          f"CI[{r.get('ci_low',float('nan')):+.4f},{r.get('ci_high',float('nan')):+.4f}]  "
          f"p1={r.get('p_onesided',float('nan')):.3f}  "
          f"ΔE均值={r.get('mean_delta',0):.3f} E_pit均值={r.get('mean_pit',0):.3f}  "
          f"|ΔE|={r.get('n_delta')} |E_pit|={r.get('n_pit')}  -> {'PASS' if r.get('passed') else 'fail/cross-zero'}")

verdict = ("source established (CI>0 under node-clustering)" if out["node"].get("passed")
           else "source SUGGESTIVE only (node-clustered CI crosses zero)")
print(f"\n判读：{verdict}")
json.dump(dict(q=q, B=B, iid=out["iid"], node=out["node"], verdict=verdict),
          open("verify_existence.json", "w"), indent=2, default=float)
print("已写 verify_existence.json")
