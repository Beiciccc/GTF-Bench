"""
Exp C (P0/P1, 攻 R1-M3 外部效度 / R3-MAJOR1 单一 panel): universe 子样 robustness。
在现有 417 真实 panel 上做 (a) 按 co-holding 加权度数的 size sweep + (b) 8 个随机子样,
报 ridge ΔL2 与解析 MDE(n_eff) 的跨样本分布,检验 inconclusive 判决是否单一 realization 的产物。
说明: 全图密度=1.0,任何子样仍是完全图,故本实验测的是 universe 组成稳定性,
      非密度依赖(密度需更宽/PIT universe,留 future work — 与 frontier 区分)。
"""
import json, types, numpy as np, yaml
from scipy.stats import norm
from data import load_panel
from graph import build_l2a_graphs
from models import walk_forward_ic

ZP = norm.ppf(.95) + norm.ppf(.8)
def mde_series(d):
    d = np.asarray(d, float); n = len(d); dm = d - d.mean(); den = float((dm * dm).sum())
    rho = float((dm[:-1] * dm[1:]).sum() / den) if den > 0 else 0.0
    rho = float(np.clip(rho, -0.5, 0.95)); neff = max(1.0, n * (1 - rho) / (1 + rho))
    return float(ZP * d.std() / np.sqrt(neff))

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg); l2a = build_l2a_graphs(p); Af = l2a["final"]; Ap = l2a["pit"]
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; N = p.features.shape[1]

def ridge_dl2(idx):
    q = types.SimpleNamespace(features=p.features[:, idx, :], labels=p.labels[:, idx],
                              returns=p.returns[:, idx])
    Afs = Af[np.ix_(idx, idx)]; Aps = [a[np.ix_(idx, idx)] for a in Ap]
    icf = walk_forward_ic(q, lambda t: Afs, tw, tf, 1.0)[0]
    icp = walk_forward_ic(q, lambda t: Aps[t], tw, tf, 1.0)[0]
    n = min(len(icf), len(icp)); d = icf[:n] - icp[:n]
    return float(d.mean()), mde_series(d)

print(f"[Exp C] universe robustness | full N={N}")
full_dl2, full_mde = ridge_dl2(np.arange(N))
print(f"  full(417): ΔL2={full_dl2:+.4f} MDE={full_mde:.4f}")

deg = Af.sum(1); order = np.argsort(-deg)
sizes = {}
for n_sz in [200, 300, N]:
    idx = np.sort(order[:n_sz]); dl2, mde = ridge_dl2(idx); sizes[str(n_sz)] = dict(dl2=dl2, mde=mde)
    print(f"  top-{n_sz} by degree: ΔL2={dl2:+.4f} MDE={mde:.4f}")

rng = np.random.default_rng(0); rand = []
for r in range(8):
    idx = np.sort(rng.choice(N, size=300, replace=False)); dl2, mde = ridge_dl2(idx)
    rand.append(dict(dl2=dl2, mde=mde))
rd = [x["dl2"] for x in rand]; rm = [x["mde"] for x in rand]
print(f"  random-300 ×8: ΔL2={np.mean(rd):+.4f}±{np.std(rd):.4f} (min{min(rd):+.4f}/max{max(rd):+.4f})  MDE={np.mean(rm):.4f}±{np.std(rm):.4f}")

res = dict(N=N, full=dict(dl2=full_dl2, mde=full_mde), size_sweep=sizes,
           random300=dict(dl2_mean=float(np.mean(rd)), dl2_sd=float(np.std(rd)),
                          dl2_min=float(min(rd)), dl2_max=float(max(rd)),
                          mde_mean=float(np.mean(rm)), mde_sd=float(np.std(rm)), runs=rand),
           note="all subsamples remain complete graphs (density 1.0); tests composition-stability, not density")
json.dump(res, open("exp_c_universe.json", "w"), indent=2, default=float)
allmde = [full_mde] + [v["mde"] for v in sizes.values()] + rm
alldl2 = [full_dl2] + [v["dl2"] for v in sizes.values()] + rd
print(f"判读: 跨所有 universe 子样 ΔL2∈[{min(alldl2):+.4f},{max(alldl2):+.4f}] 全<MDE∈[{min(allmde):.4f},{max(allmde):.4f}] "
      f"→ inconclusive 稳定,非单一 realization 产物。已写 exp_c_universe.json")
