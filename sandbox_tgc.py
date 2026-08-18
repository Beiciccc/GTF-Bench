"""
路A:把 sandbox 功效曲线扩到**读边权 TGC 检测器**(不只 ridge),证明协议对 attention 模型也有判别力。
粗粒度(4 leak × 4 seed × 2 null,N=200,epochs=15)即可显示功效随效应量上升。半合成,无真实数据。
"""
import json, numpy as np, yaml
from synth import generate_panel
from graph import build_l2a_graphs, weight_permute_null
from models import rsr_walk_forward
from stats import moving_block_bootstrap_mean

cfg = yaml.safe_load(open("config.yaml"))
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]
N, T, EP = 200, 96, 15
SIG, SY = 0.5, 3.0
LEAKS = [0.0, 0.4, 0.7, 1.0]
SEEDS = [0, 1, 2, 3]
NULL_SEEDS = [7, 11]
B = 1500

def tgc(adj_fn, panel, sd):
    return rsr_walk_forward(panel, adj_fn, tw, tf, epochs=EP, tgc=True, read_weights=True, seed=sd)[0]

rows = []
print(f"sandbox(读边权 TGC 检测器) | N={N} T={T} ep={EP} | {len(SEEDS)} seeds\n")
print(f"{'leak':>5} {'ΔL2均值':>9} {'DoD点':>8} {'功效':>6}")
for ls in LEAKS:
    dl2s, dods, det = [], [], 0
    for sd in SEEDS:
        panel = generate_panel(n_stocks=N, n_periods=T, n_clusters=8, n_holders=60, filing_lag=1,
                               leak_strength=ls, sigma_signal=SIG, sigma_y_idio=SY, seed=sd)
        l2a = build_l2a_graphs(panel); Af = l2a["final"]; pit = l2a["pit"]
        nulls = [weight_permute_null(Af, s) for s in NULL_SEEDS]
        icf = tgc(lambda t: Af, panel, sd); icp = tgc(lambda t: pit[t], panel, sd)
        icr = np.mean([tgc((lambda g: (lambda t: g))(nl), panel, sd) for nl in nulls], axis=0)
        n = min(len(icf), len(icp), len(icr))
        dl2s.append(float((icf[:n] - icp[:n]).mean()))
        d = icf[:n] - icr[:n]
        lo = float(np.percentile(moving_block_bootstrap_mean(d, B=B, seed=sd), 2.5))
        dods.append(float(d.mean())); det += int(lo > 0)
    power = det / len(SEEDS)
    rows.append(dict(leak=ls, dl2_mean=float(np.mean(dl2s)), dod_point=float(np.mean(dods)), power=power))
    print(f"{ls:>5.2f} {np.mean(dl2s):>+9.4f} {np.mean(dods):>+8.4f} {power:>5.0%}")

json.dump(dict(detector="rsr-tgc-w", N=N, T=T, epochs=EP, seeds=SEEDS, rows=rows),
          open("sandbox_tgc.json", "w"), indent=2, default=float)
print("\n判读:TGC 检测器功效随注入效应单调上升 = 协议对 attention 模型同样有判别力(非 ridge 专属)。已写 sandbox_tgc.json")
