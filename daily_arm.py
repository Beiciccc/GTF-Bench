"""
路B 日频相关性臂:功效最大的 regime,挖真阳性 + 兑现 frontier"稀疏图可检出"预测。
设计(回应评审窗口混淆):窗口匹配——clean=trailing W 日相关,leaked=centered W 日相关(含 W/2 未来),
等长,仅差是否用未来→ΔL2 干净隔离 graph-snapshot look-ahead。稀疏 top-decile(更可检出)。
周频评估(每5交易日),ridge 检测器 + weight-permute null + diff-of-diffs + moving-block bootstrap + 实测MDE。
"""
import json, numpy as np, types
from scipy.stats import norm
from daily_data import load_daily
from graph import corr_adj, sparsify, weight_permute_null
from models import walk_forward_ic
from stats import moving_block_bootstrap_mean

d = load_daily(); R = d["R"]; Td, N = R.shape
W = 60; STEP = 5; Q = 0.9; TW = 52; NULL_SEEDS = [7, 11, 17, 23, 29]
Rf = np.nan_to_num(R, nan=0.0)                       # 相关窗口用 0 填(NaN≈0.1%)

def cgraph(a, b):
    return sparsify(corr_adj(Rf[a:b]), Q)

# 周频时间戳:需 centered 窗(含未来 W/2)与 forward-5d label
ks = list(range(W, Td - W // 2 - STEP - 1, STEP))
clean, leak, feats, labs = [], [], [], []
for t in ks:
    clean.append(cgraph(t - W, t))                  # trailing:无未来
    leak.append(cgraph(t - W // 2, t + W // 2))      # centered:含 W/2 未来(等长 W)
    mom5 = Rf[t - 5:t].sum(0); mom20 = Rf[t - 20:t].sum(0); vol20 = R[t - 20:t]
    vol20 = np.nanstd(np.where(np.isfinite(vol20), vol20, np.nan), axis=0)
    f = np.stack([mom5, mom20, np.nan_to_num(vol20)], axis=1)     # [N,3]
    feats.append(f)
    fwd = R[t + 1:t + 1 + STEP]                       # forward 5-day return
    labs.append(np.nansum(np.where(np.isfinite(fwd), fwd, np.nan), axis=0))
K = len(ks)
panel = types.SimpleNamespace(features=np.stack(feats), labels=np.stack(labs))
print(f"[daily arm] N={N} 周期K={K}(每{STEP}日,W={W},约{K*STEP/252:.1f}年) | 窗口匹配 clean/leaked | 稀疏top-{int((1-Q)*100)}%")

def ic(adj_list):
    return walk_forward_ic(panel, lambda k: adj_list[k], TW, 0.1, 1.0)[0]

icc = ic(clean); icl = ic(leak)
n = min(len(icc), len(icl)); dl2 = icl[:n] - icc[:n]
# DoD vs weight-permute null(对 leaked 图逐期置换边权)
dod_per = []
for s in NULL_SEEDS:
    nulls = [weight_permute_null(leak[k], s) for k in range(K)]
    icn = ic(nulls); m = min(len(icl), len(icn)); dod_per.append(icl[:m] - icn[:m])
dod = np.mean(dod_per, axis=0)
def ci(x, B=3000):
    b = moving_block_bootstrap_mean(x, B=B, seed=0)
    lo95, hi95 = np.percentile(b, [2.5, 97.5]); lo90, hi90 = np.percentile(b, [5, 95])
    tost = {d: bool(lo90 >= -d and hi90 <= d) for d in (0.003, 0.005, 0.01)}      # 90%CI⊂[-δ,δ]→等价
    return float(lo95), float(hi95), float(np.mean(b <= 0)), tost
dl2_lo, dl2_hi, dl2_p, dl2_tost = ci(dl2); dod_lo, dod_hi, dod_p, _ = ci(dod)
def mde(x):
    xx = x - x.mean(); den = float((xx * xx).sum()); rho = float((xx[:-1] * xx[1:]).sum() / den) if den > 0 else 0
    rho = float(np.clip(rho, -0.5, 0.95)); neff = max(1.0, len(x) * (1 - rho) / (1 + rho))
    return float((norm.ppf(.95) + norm.ppf(.8)) * x.std() / np.sqrt(neff))
res = dict(N=N, K=K, W=W, step=STEP, q=Q,
           dl2_mean=float(dl2.mean()), dl2_ci=[dl2_lo, dl2_hi], dl2_p=dl2_p, dl2_tost=dl2_tost,
           dod_mean=float(dod.mean()), dod_ci_lo=dod_lo, dod_p=dod_p,
           mde=mde(dl2), detected=bool(dod_lo > 0))
print(f"  ΔL2(leaked-clean,窗口匹配)= {res['dl2_mean']:+.4f}  95%CI=[{dl2_lo:+.4f},{dl2_hi:+.4f}]  p={dl2_p:.3f}")
print(f"  DoD(leaked-null)= {res['dod_mean']:+.4f}  CI下界={dod_lo:+.4f}  p={dod_p:.3f}")
print(f"  实测MDE={res['mde']:.4f}  TOST等价: " + "  ".join(f"δ{k}={'✓' if v else '✗'}" for k, v in dl2_tost.items()))
print(f"  →  {'★ DETECTED' if res['detected'] else 'no significant leakage; powered tight bound'}")
json.dump(res, open("daily_arm.json", "w"), indent=2, default=float)
print("已写 daily_arm.json")
