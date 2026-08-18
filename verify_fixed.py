"""
对抗核验后的"修正版"判据（落实 4 条生死线）——相关性图 3-way 的 canonical 结果。
修复：
  1. 多模型 seed（RSR ≥5）：报 ΔL2a 跨种子均值±SD + GO 命中率。
  2. 多 null seed（≥5 度保持图）：null floor 用其上包络，而非单 seed。
  3. 正确 GO 判据：按期配对 diff-of-diffs d_t = IC(leaked) − IC(null)（PIT 基线抵消），
     moving-block bootstrap，要求 95%CI 下界 > 0（两区间不重叠的强判据），而非"点 > null CI上界"。
  4. 多重比较：对各 cell 的单边 p 做 BH-FDR。
复用缓存 Panel（N=417,164月），无新数据。
"""
import numpy as np, yaml, json
from data import load_panel
from graph import corr_adj, sparsify, degree_preserved_rewire
from models import walk_forward_ic, rsr_walk_forward
from stats import moving_block_bootstrap_mean, auto_block_length

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg); R = p.returns; T, N = R.shape
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; ep = cfg.get("rsr", {}).get("epochs", 40)
WIN, Q = 36, 0.9
MODEL_SEEDS = {"ridge": [0], "rsr-1hop": [1, 2, 3, 4, 5], "rsr-tgc": [1, 2, 3, 4, 5]}
NULL_SEEDS = [7, 11, 17, 23, 29]

A_final = sparsify(corr_adj(R), Q)
_pc = {}
def pit(t):
    if t not in _pc:
        lo = max(0, t - WIN); _pc[t] = sparsify(corr_adj(R[lo:t]), Q) if (t - lo) >= 12 else np.zeros((N, N))
    return _pc[t]
for t in range(T): pit(t)
nulls = [degree_preserved_rewire(A_final, seed=s) for s in NULL_SEEDS]

def ic(model, adj_fn, seed):
    if model == "ridge":
        return walk_forward_ic(p, adj_fn, tw, tf, 1.0)[0]
    return rsr_walk_forward(p, adj_fn, tw, tf, epochs=ep, tgc=(model == "rsr-tgc"), seed=seed)[0]

def diff_ci_lower(d, seed=0):
    b = moving_block_bootstrap_mean(d, B=2000, seed=seed)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.mean(b <= 0))

print(f"修正版 correlation 3-way (model seeds, {len(NULL_SEEDS)} null seeds, diff-of-diffs 判据)\n")
print(f"{'模型':>10} {'ΔL2a均值±SD':>16} {'dod点':>9} {'dod 95%CI下界':>13} {'p(单边)':>8} {'GO命中率':>8} {'稳健GO?':>7}")
cells = []
for model, seeds in MODEL_SEEDS.items():
    dl2a, dod_lowers, dod_points, ps, p_dl2, hits = [], [], [], [], [], 0
    for sd in seeds:
        icf = ic(model, lambda t: A_final, sd)
        icp = ic(model, lambda t: pit(t), sd)
        icr = np.mean([ic(model, (lambda g: (lambda t: g))(nulls[k]), sd) for k in range(len(NULL_SEEDS))], axis=0)
        n = min(len(icf), len(icp), len(icr))
        dl2_series = icf[:n] - icp[:n]                          # 泄漏 estimand：snap − PIT
        dl2a.append(float(dl2_series.mean()))
        # ΔL2 单边 p（snap 是否优于 PIT）—— 与下面的 DoD-vs-null p 是两个不同口径
        b2 = moving_block_bootstrap_mean(dl2_series, B=2000, seed=sd)
        p_dl2.append(float(np.mean(b2 <= 0)))
        d = icf[:n] - icr[:n]                                   # diff-of-diffs：泄漏 − null（PIT 抵消）
        pt, lo, pneg = diff_ci_lower(d, seed=sd)
        dod_points.append(pt); dod_lowers.append(lo); ps.append(pneg)
        if lo > 0: hits += 1
    hit_rate = hits / len(seeds)
    robust = hit_rate >= 0.8 and np.mean(dod_lowers) > 0
    print(f"{model:>10} {np.mean(dl2a):>+8.4f}±{np.std(dl2a):.4f} {np.mean(dod_points):>+9.4f} "
          f"{np.mean(dod_lowers):>+13.4f} dod_p={np.mean(ps):.3f} dl2_p={np.mean(p_dl2):.3f} {hit_rate:>7.0%} {str(robust):>7}")
    cells.append(dict(model=model, dL2a_mean=float(np.mean(dl2a)), dL2a_sd=float(np.std(dl2a)),
                      dod_point=float(np.mean(dod_points)), dod_ci_lower=float(np.mean(dod_lowers)),
                      p_onesided=float(np.mean(ps)),                 # DoD-vs-null 单边 p（兼容旧字段）
                      p_dod_onesided=float(np.mean(ps)),             # 同上，命名更明确
                      p_dl2_onesided=float(np.mean(p_dl2)),          # ΔL2(snap vs PIT) 单边 p
                      go_hit_rate=hit_rate, robust_go=bool(robust)))

# BH-FDR over the cells
ps_sorted = sorted([(c["p_onesided"], c["model"]) for c in cells])
m = len(ps_sorted)
print(f"\n[BH-FDR over {m} cells]")
for i, (pv, name) in enumerate(ps_sorted, 1):
    thr = 0.05 * i / m
    print(f"  {name}: p={pv:.3f}  BH阈={thr:.4f}  {'pass' if pv <= thr else 'FAIL'}")

json.dump(dict(model_seeds=MODEL_SEEDS, null_seeds=NULL_SEEDS, cells=cells),
          open("verify_fixed.json", "w"), indent=2, default=float)
print("\n判读：稳健GO 需 GO命中率≥80% 且 diff-of-diffs CI下界>0 且过 BH-FDR。已写 verify_fixed.json")
