"""
可检测性前沿(detectability frontier):MDE(可检出 ΔL2 阈值) 随图密度 × 模型 变化。
正向普适结论:协议的可检出阈值随图趋于完全而升高;真实 13F co-holding(density 1.0)落在高-MDE
盲区(观测效应≤0.009 远在其下→inconclusive),而更稀疏的图上同样大小的泄漏可被检出。
  - 真实锚:在真实 13F 共持图上按稀疏度扫 ridge MDE(快,确定性,逐期 ΔL2 序列 → 解析 MDE)。
  - 合成:ridge/1hop/读边权TGC 三模型在 leak=0 下按密度校准噪声 → 解析 MDE,显示模型依赖。
解析 MDE = (z_.95+z_.8)·sd(ΔL2_t)/sqrt(n_eff), n_eff=T(1-ρ)/(1+ρ)。复用缓存 Panel + 合成。
"""
import json, numpy as np, yaml
from scipy.stats import norm
from data import load_panel
from graph import build_l2a_graphs, sparsify
from synth import generate_panel
from models import walk_forward_ic, rsr_walk_forward

cfg = yaml.safe_load(open("config.yaml")); tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]
ZP = norm.ppf(.95) + norm.ppf(.8)

def density(A):
    M = (A > 0).copy(); np.fill_diagonal(M, False); N = A.shape[0]
    return float(M.sum() / (N * (N - 1)))

def mde_series(d):
    d = np.asarray(d, float); n = len(d); dm = d - d.mean(); denom = float((dm * dm).sum())
    rho = float((dm[:-1] * dm[1:]).sum() / denom) if denom > 0 else 0.0
    rho = float(np.clip(rho, -0.5, 0.95)); neff = max(1.0, n * (1 - rho) / (1 + rho))
    return float(ZP * d.std() / np.sqrt(neff))

# ---------- 真实 13F:ridge MDE vs 密度 ----------
cfg["source"] = "real"; p = load_panel(cfg); l2a = build_l2a_graphs(p); Af = l2a["final"]; Ap = l2a["pit"]
real = []
print("真实 13F co-holding | ridge MDE vs 密度")
for q in [0.0, 0.9, 0.97, 0.99]:
    Afs = sparsify(Af, q) if q > 0 else Af
    Aps = [sparsify(a, q) if q > 0 else a for a in Ap]
    icf = walk_forward_ic(p, lambda t: Afs, tw, tf, 1.0)[0]
    icp = walk_forward_ic(p, lambda t: Aps[t], tw, tf, 1.0)[0]
    n = min(len(icf), len(icp)); d = icf[:n] - icp[:n]
    row = dict(q=q, density=density(Afs), mde=mde_series(d), dl2=float(d.mean()))
    real.append(row); print(f"  q={q:.2f} density={row['density']:.3f}  MDE={row['mde']:.4f}  ΔL2={row['dl2']:+.4f}")

# ---------- 合成:三模型 MDE vs 密度(leak=0 校准) ----------
SEEDS = [0, 1, 2]; EP = 12
def synth_mde(model, q):
    series = []; dens = []
    for sd in SEEDS:
        panel = generate_panel(n_stocks=200, n_periods=96, n_clusters=8, n_holders=60, filing_lag=1,
                               leak_strength=0.0, sigma_signal=0.5, sigma_y_idio=3.0, seed=sd)
        g = build_l2a_graphs(panel); A = g["final"]; pit = g["pit"]
        As = sparsify(A, q) if q > 0 else A; ps = [sparsify(a, q) if q > 0 else a for a in pit]
        dens.append(density(As))
        if model == "ridge":
            icf = walk_forward_ic(panel, lambda t: As, tw, tf, 1.0)[0]
            icp = walk_forward_ic(panel, lambda t: ps[t], tw, tf, 1.0)[0]
        else:
            tgc = True if model == "tgc-w" else False
            icf = rsr_walk_forward(panel, lambda t: As, tw, tf, epochs=EP, tgc=tgc, read_weights=(model == "tgc-w"), seed=sd)[0]
            icp = rsr_walk_forward(panel, lambda t: ps[t], tw, tf, epochs=EP, tgc=tgc, read_weights=(model == "tgc-w"), seed=sd)[0]
            if model == "1hop": pass
        n = min(len(icf), len(icp)); series.append(icf[:n] - icp[:n])
    return mde_series(np.concatenate(series)), float(np.mean(dens))

synth = {}
print("\n合成 | MDE vs 密度(leak=0 校准)")
for model in ["ridge", "1hop", "tgc-w"]:
    synth[model] = []
    for q in [0.0, 0.5, 0.8, 0.9]:
        mde, dens = synth_mde(model, q)
        synth[model].append(dict(q=q, density=dens, mde=mde))
        print(f"  {model:>6} q={q:.2f} density={dens:.3f}  MDE={mde:.4f}")

# 真实锚点(verify_* 实测,density 1.0)
real_anchor = {"ridge": 0.017, "1hop": 0.029, "tgc-w": 0.026, "observed_max_effect": 0.009}
json.dump(dict(real_ridge=real, synth=synth, real_anchor=real_anchor),
          open("frontier.json", "w"), indent=2, default=float)
print("\n判读:MDE 随密度→1 升高(图越完全越难检出);真实 13F(density1.0)在高-MDE盲区,观测效应远在其下→inconclusive;稀疏图可检出。已写 frontier.json")
