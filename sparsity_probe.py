"""
边界验证：稠密真实共持图下，TGC 的"虚高=稳定性非泄漏"结论靠的是"节点置换≈不变"。
本脚本在多个稀疏度下重测 TGC 的 ΔL2a vs null floor —— 稀疏图下置换会真正改变结构：
  若 ΔL2a 仍≈null floor → "稳定性非泄漏"结论稳健；
  若 ΔL2a 显著>null floor → 稀疏图下出现真泄漏（虚高确实来自特定边的未来信息）。
复用缓存 Panel（N=417），无需重解析。
"""
import numpy as np, yaml, json
from data import load_panel
from graph import sparsify, degree_preserved_rewire
from models import rsr_walk_forward
from stats import diff_ci

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg)
N = p.returns.shape[1]
A_final = p.A_final
A_pit = p.A_pit
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]
ep = cfg.get("rsr", {}).get("epochs", 40)

print(f"Panel N={N}, 月数={len(A_pit)}; 各稀疏度跑 TGC-RSR(epochs={ep})\n")
print(f"{'稀疏度q':>8} {'保留边%':>8} {'ΔL2a点':>9} {'ΔL2a CI':>20} {'null点':>9} {'null CI上':>9} {'>null?':>7}")
rows = []
for q in [0.0, 0.9, 0.97, 0.99]:
    Af = sparsify(A_final, q)
    # 预计算稀疏化的 pit（按 id 去重，避免重复计算）
    cache = {}
    def spit(t):
        a = A_pit[t]; k = id(a)
        if k not in cache:
            cache[k] = sparsify(a, q)
        return cache[k]
    dens = float((Af > 0).sum()) / (N * (N - 1))
    rew = degree_preserved_rewire(Af, seed=7)
    icf, _ = rsr_walk_forward(p, lambda t: Af, tw, tf, epochs=ep, tgc=True, seed=1)
    icp, _ = rsr_walk_forward(p, spit, tw, tf, epochs=ep, tgc=True, seed=1)
    icr, _ = rsr_walk_forward(p, lambda t: rew, tw, tf, epochs=ep, tgc=True, seed=1)
    d = diff_ci(icf, icp, B=2000, seed=1)
    nf = diff_ci(icr, icp, B=2000, seed=2)
    exceeds = d["point"] > nf["ci_high"]
    print(f"{q:>8.2f} {dens*100:>7.1f}% {d['point']:>+9.4f} "
          f"[{d['ci_low']:+.4f},{d['ci_high']:+.4f}] {nf['point']:>+9.4f} {nf['ci_high']:>+9.4f} {str(exceeds):>7}")
    rows.append(dict(q=q, density=dens, dL2a=d["point"], dL2a_ci=[d["ci_low"], d["ci_high"]],
                     null_point=nf["point"], null_cihi=nf["ci_high"], exceeds_null=bool(exceeds)))

json.dump(rows, open("sparsity_probe.json", "w"), indent=2, default=float)
print("\n判读：若所有稀疏度下 ΔL2a 点 ≈ null 点且 >null?=False → '稳定性非泄漏'稳健；")
print("      若某稀疏度 >null?=True → 该稀疏度下出现真泄漏。已写 sparsity_probe.json")
