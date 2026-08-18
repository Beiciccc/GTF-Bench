"""
P0 硬修：共持图旗舰 cell 的诚实再测——非退化 null(边权置换) + 多模型种子 + 多 null 种子
+ diff-of-diffs + 每 cell 实测 MDE + BH-FDR。直接回应 reviewer 的 CRITICAL①(退化null)、
④(单种子旗舰)与 MDE②。复用缓存 Panel（真实共持 A_pit/A_final, N=417,164月）。
"""
import json, numpy as np, yaml
from scipy.stats import norm
from data import load_panel
from graph import build_l2a_graphs, weight_permute_null
from models import walk_forward_ic, rsr_walk_forward
from stats import moving_block_bootstrap_mean

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg)
l2a = build_l2a_graphs(p)                       # 真实共持图
A_final = l2a["final"]; A_pit = l2a["pit"]
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; ep = cfg.get("rsr", {}).get("epochs", 40)
MODEL_SEEDS = {"ridge": [0], "rsr-1hop": [1, 2, 3, 4, 5], "rsr-tgc": [1, 2, 3, 4, 5]}
NULL_SEEDS = [7, 11, 17, 23, 29]
nulls = [weight_permute_null(A_final, s) for s in NULL_SEEDS]

# null 非退化性自检：边权置换后与原图的 IC 是否不同（对 TGC）
deg_check = None

def ic(model, adj_fn, seed):
    if model == "ridge":
        return walk_forward_ic(p, adj_fn, tw, tf, 1.0)[0]
    return rsr_walk_forward(p, adj_fn, tw, tf, epochs=ep, tgc=(model == "rsr-tgc"), seed=seed)[0]

def mb(d, seed=0):
    return moving_block_bootstrap_mean(d, B=2000, seed=seed)

print(f"共持图 P0 再测 | N={A_final.shape[0]} | 非退化 null=weight-permute | {len(NULL_SEEDS)} null seeds\n")
print(f"{'模型':>9} {'ΔL2a均值±SD':>15} {'dod点':>8} {'dod CI下界':>11} {'p':>6} {'GO率':>6} {'实测MDE':>8} {'稳健GO?':>7}")
cells = []
for model, seeds in MODEL_SEEDS.items():
    dl2a, dod_pts, dod_los, ps, p_dl2, hits, sds = [], [], [], [], [], 0, []
    for sd in seeds:
        icf = ic(model, lambda t: A_final, sd)
        icp = ic(model, lambda t: A_pit[t], sd)
        icr = np.mean([ic(model, (lambda g: (lambda t: g))(nulls[k]), sd) for k in range(len(NULL_SEEDS))], axis=0)
        n = min(len(icf), len(icp), len(icr))
        dl2_series = icf[:n] - icp[:n]                          # 泄漏 estimand：snap − PIT
        dl2a.append(float(dl2_series.mean()))
        p_dl2.append(float(np.mean(mb(dl2_series, seed=sd) <= 0)))   # ΔL2 单边 p（区别于 DoD p）
        d = icf[:n] - icr[:n]; sds.append(float(d.std()))
        boot = mb(d, seed=sd); lo = float(np.percentile(boot, 2.5))
        dod_pts.append(float(d.mean())); dod_los.append(lo); ps.append(float(np.mean(boot <= 0)))
        if lo > 0: hits += 1
    n_eff = n  # 测试期数
    sd_mean = float(np.mean(sds))
    mde = float((norm.ppf(.95) + norm.ppf(.8)) * sd_mean / np.sqrt(max(1, n_eff)))
    hit_rate = hits / len(seeds)
    robust = hit_rate >= 0.8 and np.mean(dod_los) > 0
    print(f"{model:>9} {np.mean(dl2a):>+8.4f}±{np.std(dl2a):.4f} {np.mean(dod_pts):>+8.4f} "
          f"{np.mean(dod_los):>+11.4f} {np.mean(ps):>6.3f} {hit_rate:>6.0%} {mde:>+8.4f} {str(robust):>7}")
    cells.append(dict(model=model, dL2a_mean=float(np.mean(dl2a)), dL2a_sd=float(np.std(dl2a)),
                      dod_point=float(np.mean(dod_pts)), dod_ci_lower=float(np.mean(dod_los)),
                      p=float(np.mean(ps)), p_dod_onesided=float(np.mean(ps)),
                      p_dl2_onesided=float(np.mean(p_dl2)),
                      go_hit_rate=hit_rate, empirical_mde=mde, robust_go=bool(robust)))

# 非退化性证明：对 TGC，单 seed 下 final vs weight-permute-null 的 ΔL2 是否≠0（退化时应≈0）
icf_t = ic("rsr-tgc", lambda t: A_final, 1)
icr_t = ic("rsr-tgc", lambda t: nulls[0], 1)
nn = min(len(icf_t), len(icr_t))
deg_check = float((icf_t[:nn] - icr_t[:nn]).mean())
print(f"\n[非退化性自检] TGC: ΔL2(final − weight_permute_null), seed1 = {deg_check:+.4f}  "
      f"(退化 null 会≈0；非0 即证明该 null 对 attention 非不变)")

ps_sorted = sorted([(c["p"], c["model"]) for c in cells]); m = len(ps_sorted)
print(f"\n[BH-FDR over {m} cells]")
for i, (pv, nm) in enumerate(ps_sorted, 1):
    print(f"  {nm}: p={pv:.3f} BH阈={0.05*i/m:.4f} {'pass' if pv <= 0.05*i/m else 'FAIL'}")
json.dump(dict(modality="co-holding", null="weight_permute", model_seeds=MODEL_SEEDS,
               null_seeds=NULL_SEEDS, nondegeneracy_check=deg_check, cells=cells),
          open("verify_coholding.json", "w"), indent=2, default=float)
print("\n已写 verify_coholding.json")
