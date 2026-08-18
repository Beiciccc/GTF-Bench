"""
P1-8 多种子 TOST + P1-9 pooled (seed×period) cluster bootstrap(作者自承的 DoD rigorous target)。
共持模态,逐(模型种子×期)保存 ΔL2 与 DoD 序列;再:
  - pooled cluster bootstrap:重采样种子(有放回)×对每种子 moving-block 重采样期,合并取均值 → DoD 的 95%CI;
  - 多种子 TOST:对 pooled ΔL2 grand mean 的 90%CI 是否 ⊂ [-δ,+δ] 判等价(δ=0.01/0.02)。
复用缓存 Panel。重训 RSR,慢。
"""
import json, numpy as np, yaml
from data import load_panel
from graph import build_l2a_graphs, weight_permute_null
from models import walk_forward_ic, rsr_walk_forward
from stats import auto_block_length

cfg = yaml.safe_load(open("config.yaml")); cfg["source"] = "real"
p = load_panel(cfg); l2a = build_l2a_graphs(p); A_final = l2a["final"]; A_pit = l2a["pit"]
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; ep = cfg.get("rsr", {}).get("epochs", 40)
MODEL_SEEDS = {"ridge": [0], "rsr-1hop": [1, 2, 3, 4, 5], "rsr-tgc": [1, 2, 3, 4, 5]}
NULL_SEEDS = [7, 11, 17, 23, 29]
nulls = [weight_permute_null(A_final, s) for s in NULL_SEEDS]
rng = np.random.default_rng(0)

def ic(model, adj_fn, seed):
    if model == "ridge":
        return walk_forward_ic(p, adj_fn, tw, tf, 1.0)[0]
    return rsr_walk_forward(p, adj_fn, tw, tf, epochs=ep, tgc=(model == "rsr-tgc"), seed=seed)[0]

def block_resample(x, blk, rng):
    n = len(x); out = []
    while len(out) < n:
        s = int(rng.integers(0, max(1, n - blk + 1))); out.extend(x[s:s + blk])
    return np.array(out[:n])

cells = []
for model, seeds in MODEL_SEEDS.items():
    DoD, DL2 = [], []                              # 每元素=一个种子的逐期序列
    for sd in seeds:
        icf = ic(model, lambda t: A_final, sd); icp = ic(model, lambda t: A_pit[t], sd)
        icr = np.mean([ic(model, (lambda g: (lambda t: g))(nulls[k]), sd) for k in range(len(NULL_SEEDS))], axis=0)
        n = min(len(icf), len(icp), len(icr))
        DoD.append(icf[:n] - icr[:n]); DL2.append(icf[:n] - icp[:n])
    blk = max(2, auto_block_length(DoD[0]))
    # pooled (seed×period) cluster bootstrap
    def pooled_boot(series_list, B=3000):
        S = len(series_list); means = np.empty(B)
        for b in range(B):
            picks = rng.integers(0, S, S)          # 重采样种子(簇)
            pooled = np.concatenate([block_resample(series_list[i], blk, rng) for i in picks])
            means[b] = pooled.mean()
        return means
    dod_boot = pooled_boot(DoD); dl2_boot = pooled_boot(DL2)
    dod_lo, dod_hi = np.percentile(dod_boot, [2.5, 97.5])
    dl2_lo90, dl2_hi90 = np.percentile(dl2_boot, [5, 95])     # TOST 用 90%CI
    tost = {d: bool(dl2_lo90 >= -d and dl2_hi90 <= d) for d in (0.01, 0.02)}
    cells.append(dict(model=model, n_seeds=len(seeds),
                      dl2_grand_mean=float(np.mean([s.mean() for s in DL2])),
                      dod_grand_mean=float(np.mean([s.mean() for s in DoD])),
                      pooled_dod_ci=[float(dod_lo), float(dod_hi)],
                      pooled_dl2_ci90=[float(dl2_lo90), float(dl2_hi90)],
                      block=int(blk), tost_equivalent=tost))
    print(f"{model:>9}: pooled DoD 95%CI=[{dod_lo:+.4f},{dod_hi:+.4f}]  "
          f"ΔL2 90%CI=[{dl2_lo90:+.4f},{dl2_hi90:+.4f}]  TOST δ0.01={tost[0.01]} δ0.02={tost[0.02]}")

json.dump(dict(modality="co-holding", model_seeds=MODEL_SEEDS, null_seeds=NULL_SEEDS, cells=cells),
          open("pooled_tost.json", "w"), indent=2, default=float)
print("\n判读:pooled CI 同时含种子与期(自相关)方差;TOST 90%CI⊄[-δ,δ] → 不能宣称等价(无泄漏)。已写 pooled_tost.json")
