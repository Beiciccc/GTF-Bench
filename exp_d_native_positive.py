"""
Exp D (nice-to-have, native 阳性对照): 在**真实 13F 共持图拓扑**上注入已知大小的 L2 泄漏,
证明协议在 native 图(而非仅合成 cluster partition)上能报阳 → 把"validity 仅靠合成"升级为更强证据。
机制(真实图为完全图,差异在边权):标签加 λ·(Â_snap @ u),u 作为可见特征 → snap 臂经加权传播
Â_snap@u 恰好恢复注入项、PIT 臂 Â_pit@u 不匹配 → ΔL2=IC(snap)−IC(pit)∝λ,且仅 snapshot 边权
携带该未来相关结构=忠实 L2(edge-timing)泄漏。跑完整协议(ΔL2 + 非退化 null DoD,95%下界>0 判检出)。
ridge 检测器,多注入种子。复用缓存 Panel。CPU 分钟级。
"""
import json, numpy as np, yaml
from data import load_panel
from graph import build_l2a_graphs, weight_permute_null, normalize_adj
from models import walk_forward_ic
from stats import moving_block_bootstrap_mean
import types

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg); l2a = build_l2a_graphs(p); Af = l2a["final"]; Ap = l2a["pit"]
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]
T, N, _ = p.features.shape
Ahat_snap = normalize_adj(Af)
Ahat_pit = [normalize_adj(a) for a in Ap]
NULL_SEEDS = [7, 11, 17]; INJ_SEEDS = [1, 2, 3]; LAMBDAS = [0.0, 0.5, 1.0, 2.0]; B = 2000

def make_leaked(lam, seed):
    """造注入面板:label += λ·(Â_snap@u),u 标准化后并入特征。返回 SimpleNamespace(features,labels,returns)。"""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((T, N))
    U = (U - U.mean(1, keepdims=True)) / (U.std(1, keepdims=True) + 1e-9)
    inj = np.stack([Ahat_snap @ U[t] for t in range(T)])              # [T,N] snapshot-传播信号
    inj = inj / (np.nanstd(inj) + 1e-9)                                # 标准化使 λ 量纲可解
    feats = np.concatenate([p.features, U[:, :, None]], axis=2)        # u 作为可见特征
    labs = p.labels + lam * inj
    return types.SimpleNamespace(features=feats, labels=labs, returns=p.returns)

def protocol(panel):
    icf = walk_forward_ic(panel, lambda t: Af, tw, tf, 1.0)[0]
    icp = walk_forward_ic(panel, lambda t: Ap[t], tw, tf, 1.0)[0]
    nulls = [weight_permute_null(Af, s) for s in NULL_SEEDS]
    icr = np.mean([walk_forward_ic(panel, (lambda g: (lambda t: g))(nl), tw, tf, 1.0)[0] for nl in nulls], axis=0)
    n = min(len(icf), len(icp), len(icr))
    dl2 = float((icf[:n] - icp[:n]).mean())
    d = icf[:n] - icr[:n]
    lo = float(np.percentile(moving_block_bootstrap_mean(d, B=B, seed=0), 2.5))
    return dl2, float(d.mean()), bool(lo > 0)

print(f"[Exp D native 阳性对照] 真实 13F 图 N={N} T={T} | {len(LAMBDAS)}×{len(INJ_SEEDS)} 注入 | ridge+非退化null")
rows = []
for lam in LAMBDAS:
    dl2s, dods, det = [], [], 0
    for sd in INJ_SEEDS:
        panel = make_leaked(lam, sd)
        dl2, dod, hit = protocol(panel)
        dl2s.append(dl2); dods.append(dod); det += int(hit)
    row = dict(lam=lam, dl2_mean=float(np.mean(dl2s)), dl2_sd=float(np.std(dl2s)),
               dod_point=float(np.mean(dods)), power=det / len(INJ_SEEDS))
    rows.append(row)
    print(f"  λ={lam:>4.2f}  ΔL2={row['dl2_mean']:>+8.4f}±{row['dl2_sd']:.4f}  DoD={row['dod_point']:>+8.4f}  检出率={row['power']:.0%}")
res = dict(design="native_positive_control_real_13F", N=N, T=T, lambdas=LAMBDAS,
           inj_seeds=INJ_SEEDS, null_seeds=NULL_SEEDS, rows=rows)
json.dump(res, open("exp_d_native_positive.json", "w"), indent=2, default=float)
base = rows[0]["dl2_mean"]
print(f"判读: λ=0 时 ΔL2≈{base:+.4f}(无注入≈0,不误报); λ↑ → ΔL2↑、检出率→1 = 协议在真实图拓扑上能报阳(非仅合成)。已写 exp_d_native_positive.json")
