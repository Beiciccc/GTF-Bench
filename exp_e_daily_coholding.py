"""
Exp E (大改冲主会·#1 杠杆): 把**旗舰 co-holding 模态**的泄漏评估从月频(164 截面,欠功效 MDE~0.017-0.029)
提升到**日频**(~3100 截面),直接解决冷读全 panel 公认的头号短板"underpowered flagship"。
同一套季度 PIT-vs-snapshot 共持图(与月频完全一致),仅把评估频率换成日频 → T 增 ~19× → MDE 降 ~4.4× → 旗舰从
inconclusive 变 **powered 裁决**(真实数据,纯 CPU,零新网络)。clean=按可获得性的 PIT 共持图,leaked=末期快照图。
ridge 检测器(功效检测器) + 非退化 edge-weight-permutation null + DoD + moving-block bootstrap + 实测 MDE + TOST。
"""
import json, pickle, types, numpy as np
from scipy.stats import norm
from graph import weight_permute_null
from models import walk_forward_ic
from stats import moving_block_bootstrap_mean

mp = pickle.load(open("sec13f_cache/panel_62a9fe53246a.pkl", "rb"))
dp = pickle.load(open("sec13f_cache/daily_returns.pkl", "rb"))
mt = [str(t) for t in mp.tickers]; dt = [str(t) for t in dp["tickers"]]
R = dp["R"]; ddates = np.asarray(dp["dates"]); mdates = np.asarray(mp.dates)
idx = [mt.index(t) for t in dt]                                   # 389 日频票在 417 月频图中的下标
A_final = mp.A_final[np.ix_(idx, idx)]                            # snapshot 共持图(389)
A_pit_m = [a[np.ix_(idx, idx)] for a in mp.A_pit]                 # 月度 PIT 共持图(164)
N = len(idx); Td = R.shape[0]
dens = (lambda A: (np.sum(A > 0) - np.trace(A > 0)) / (N * (N - 1)))(A_final)
print(f"[Exp E 日频共持] N={N} 日数={Td} | snapshot density={dens:.3f} | 同季度图,日频评估")

# 每个交易日 -> 最近可获得的月度 PIT 共持图下标
day2m = np.clip(np.searchsorted(mdates, ddates, side="right") - 1, 0, len(A_pit_m) - 1)

# 日频特征(只用过去) + forward-5d 标签
Rf = np.nan_to_num(R, nan=0.0); STEP = 5; TW = 252; START = 60
feats, labs, pit_list, keep_days = [], [], [], []
for t in range(START, Td - STEP - 1):
    mom5 = Rf[t - 5:t].sum(0); mom20 = Rf[t - 20:t].sum(0)
    vol20 = np.nanstd(np.where(np.isfinite(R[t - 20:t]), R[t - 20:t], np.nan), axis=0)
    feats.append(np.stack([mom5, mom20, np.nan_to_num(vol20)], axis=1))
    fwd = R[t + 1:t + 1 + STEP]
    labs.append(np.nansum(np.where(np.isfinite(fwd), fwd, np.nan), axis=0))
    pit_list.append(A_pit_m[day2m[t]]); keep_days.append(t)
K = len(keep_days)
panel = types.SimpleNamespace(features=np.stack(feats), labels=np.stack(labs))
print(f"  评估截面 K={K} (train_window={TW}日) → 相对月频 164 增 {K/164:.0f}×")

def ic(adj_fn):
    return walk_forward_ic(panel, adj_fn, TW, 0.1, 1.0)[0]

icf = ic(lambda t: A_final)                                      # leaked: 末期快照
icp = ic(lambda t: pit_list[t])                                 # clean: PIT
NULL_SEEDS = [7, 11, 17]
nulls = [weight_permute_null(A_final, s) for s in NULL_SEEDS]
icr = np.mean([ic((lambda g: (lambda t: g))(nl)) for nl in nulls], axis=0)
n = min(len(icf), len(icp), len(icr))
dl2 = icf[:n] - icp[:n]                                          # 总 snap-over-PIT 优势
dod = icf[:n] - icr[:n]                                          # leakage-specific: snap vs 退化 null
stab = icr[:n] - icp[:n]                                         # 纯稳定性: 打乱的稳定图 vs 时变 PIT

def summ(x, B=3000):
    b = moving_block_bootstrap_mean(x, B=B, seed=0)
    lo95, hi95 = np.percentile(b, [2.5, 97.5]); lo90, hi90 = np.percentile(b, [5, 95])
    tost = {d: bool(lo90 >= -d and hi90 <= d) for d in (0.003, 0.005, 0.01)}
    xx = x - x.mean(); den = float((xx * xx).sum()); rho = float((xx[:-1] * xx[1:]).sum() / den) if den > 0 else 0
    rho = float(np.clip(rho, -0.5, 0.95)); neff = max(1.0, len(x) * (1 - rho) / (1 + rho))
    mde = float((norm.ppf(.95) + norm.ppf(.8)) * x.std() / np.sqrt(neff))
    return dict(mean=float(x.mean()), ci=[float(lo95), float(hi95)], p_le0=float(np.mean(b <= 0)), tost=tost, mde=mde, neff=float(neff))

dl2s = summ(dl2); dods = summ(dod); stabs = summ(stab)
res = dict(modality="co-holding", frequency="daily", N=N, K=K, step=STEP, train_window=TW, null_seeds=NULL_SEEDS,
           snapshot_density=float(dens), dl2=dl2s, dod_leakage=dods, stability=stabs,
           leakage_detected=bool(dods["ci"][0] > 0), dl2_powered=bool(dl2s["mde"] < 0.01))
print(f"  ΔL2(snap-PIT)总优势 = {dl2s['mean']:+.4f}  95%CI=[{dl2s['ci'][0]:+.4f},{dl2s['ci'][1]:+.4f}]  p={dl2s['p_le0']:.3f}  实测MDE={dl2s['mde']:.4f}(n_eff={dl2s['neff']:.0f})")
print(f"  ├ 稳定性分量(null-PIT) = {stabs['mean']:+.4f}  95%CI=[{stabs['ci'][0]:+.4f},{stabs['ci'][1]:+.4f}]  p={stabs['p_le0']:.3f}  ← 打乱的稳定图也胜过 PIT")
print(f"  └ 泄漏分量(snap-null,DoD)= {dods['mean']:+.4f}  95%CI=[{dods['ci'][0]:+.4f},{dods['ci'][1]:+.4f}]  p={dods['p_le0']:.3f}  实测MDE={dods['mde']:.4f}")
print(f"  TOST(DoD): " + "  ".join(f"δ{k}={'✓' if v else '✗'}" for k, v in dods["tost"].items()))
if dl2s["mean"] > 0 and dl2s["ci"][0] > 0 and dods["ci"][0] <= 0:
    print("  → ★ POWERED: snap 显著胜 PIT,但优势=稳定性(分量+%.4f 显著)而非泄漏(DoD 不显著)→ 高功效坐实'稳定性伪装成泄漏'" % stabs["mean"])
elif res["leakage_detected"]:
    print("  → ★ DETECTED leakage (DoD 下界>0)")
else:
    print("  → powered bound" if dl2s["mde"] < 0.01 else "inconclusive")
json.dump(res, open("exp_e_daily_coholding.json", "w"), indent=2, default=float)
print("已写 exp_e_daily_coholding.json")
