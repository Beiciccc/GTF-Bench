"""
Exp B (P0, 攻 R1-CRITICAL C1): daily 相关性臂的"非重叠"敏感性检验。
原 daily_arm: leaked=centered 窗 [t-30,t+30] 与 forward label [t+1,t+5] 时间重叠
  → 实为 L1 节点级 label leakage,非 L2 graph-snapshot。reviewer 指出"重叠→对 upper bound
  保守"方向论证有误。本检验把 label 移到 leaked 窗之后 [t+W/2+1, t+W/2+STEP],使 leaked 图窗
  与 label 严格不重叠 → 仅隔离 graph-snapshot look-ahead(用未来相关性建边,但不含 label 收益)。
窗口仍匹配(clean/leaked 均 60 日),重报 ΔL2/DoD/TOST/MDE,与 daily_arm.json 对照。
"""
import json, numpy as np, types
from scipy.stats import norm
from daily_data import load_daily
from graph import corr_adj, sparsify, weight_permute_null
from models import walk_forward_ic
from stats import moving_block_bootstrap_mean

d = load_daily(); R = d["R"]; Td, N = R.shape
W = 60; STEP = 5; Q = 0.9; TW = 52; NULL_SEEDS = [7, 11, 17, 23, 29]
Rf = np.nan_to_num(R, nan=0.0)

def cgraph(a, b):
    return sparsify(corr_adj(Rf[a:b]), Q)

# label 起点 = leaked 窗末尾 t+W/2 之后,确保 leaked 图窗与 label 不重叠
ks = list(range(W, Td - W // 2 - STEP - 1, STEP))
clean, leak, feats, labs = [], [], [], []
for t in ks:
    clean.append(cgraph(t - W, t))                       # trailing 60d: 无未来
    leak.append(cgraph(t - W // 2, t + W // 2))           # centered 60d: 含未来,但止于 t+30
    mom5 = Rf[t - 5:t].sum(0); mom20 = Rf[t - 20:t].sum(0); vol20 = R[t - 20:t]
    vol20 = np.nanstd(np.where(np.isfinite(vol20), vol20, np.nan), axis=0)
    feats.append(np.stack([mom5, mom20, np.nan_to_num(vol20)], axis=1))
    L0 = t + W // 2 + 1                                   # label 起点严格在 leaked 窗(止于 t+30)之后
    fwd = R[L0:L0 + STEP]                                 # forward 5-day,与 leaked 窗 0 重叠
    labs.append(np.nansum(np.where(np.isfinite(fwd), fwd, np.nan), axis=0))
K = len(ks)
panel = types.SimpleNamespace(features=np.stack(feats), labels=np.stack(labs))
gap = W // 2 + 1 - (W // 2)            # label 起点 - leaked 窗末尾 = 1 日 gap (无重叠)
print(f"[daily 非重叠] N={N} K={K} | leaked 窗止于 t+{W//2}, label 始于 t+{W//2+1} (gap≥1, 无 label 重叠) | 稀疏 top-{int((1-Q)*100)}%")

def ic(adj_list):
    return walk_forward_ic(panel, lambda k: adj_list[k], TW, 0.1, 1.0)[0]

icc = ic(clean); icl = ic(leak)
n = min(len(icc), len(icl)); dl2 = icl[:n] - icc[:n]
dod_per = []
for s in NULL_SEEDS:
    nulls = [weight_permute_null(leak[k], s) for k in range(K)]
    icn = ic(nulls); m = min(len(icl), len(icn)); dod_per.append(icl[:m] - icn[:m])
dod = np.mean(dod_per, axis=0)
def ci(x, B=3000):
    b = moving_block_bootstrap_mean(x, B=B, seed=0)
    lo95, hi95 = np.percentile(b, [2.5, 97.5])
    lo90, hi90 = np.percentile(b, [5, 95])
    tost = {dd: bool(lo90 >= -dd and hi90 <= dd) for dd in (0.003, 0.005, 0.01)}
    return float(lo95), float(hi95), float(np.mean(b <= 0)), tost
dl2_lo, dl2_hi, dl2_p, dl2_tost = ci(dl2); dod_lo, dod_hi, dod_p, _ = ci(dod)
def mde(x):
    xx = x - x.mean(); den = float((xx * xx).sum()); rho = float((xx[:-1] * xx[1:]).sum() / den) if den > 0 else 0
    rho = float(np.clip(rho, -0.5, 0.95)); neff = max(1.0, len(x) * (1 - rho) / (1 + rho))
    return float((norm.ppf(.95) + norm.ppf(.8)) * x.std() / np.sqrt(neff))
res = dict(design="non_overlapping_label", N=N, K=K, W=W, step=STEP, q=Q, label_start_offset=W // 2 + 1,
           dl2_mean=float(dl2.mean()), dl2_ci=[dl2_lo, dl2_hi], dl2_p=dl2_p, dl2_tost=dl2_tost,
           dod_mean=float(dod.mean()), dod_ci_lo=dod_lo, dod_p=dod_p,
           mde=mde(dl2), detected=bool(dod_lo > 0))
print(f"  ΔL2(leaked-clean,非重叠)= {res['dl2_mean']:+.4f}  95%CI=[{dl2_lo:+.4f},{dl2_hi:+.4f}]  p={dl2_p:.3f}")
print(f"  DoD(leaked-null)= {res['dod_mean']:+.4f}  CI下界={dod_lo:+.4f}  p={dod_p:.3f}")
print(f"  实测MDE={res['mde']:.4f}  TOST: " + "  ".join(f"δ{k}={'✓' if v else '✗'}" for k, v in dl2_tost.items()))
print(f"  →  {'★ DETECTED' if res['detected'] else 'non-significant; powered bound (label 无重叠,纯 graph-snapshot)'}")
json.dump(res, open("daily_arm_nonoverlap.json", "w"), indent=2, default=float)
print("已写 daily_arm_nonoverlap.json")
