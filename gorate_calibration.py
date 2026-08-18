"""
P2 校准：go-rate 阈值的 per-cell 假阳性率(FPR)标定。
论文用"go-rate≥4/5"(5 模型种子中 95% DoD 下界>0 的占比)作稳健阈值,但阈值此前无统计依据。
本脚本在 **leak=0(无 graph-snapshot 泄漏)** 的半合成面板上,用有种子随机性的 RSR-1hop 检测器,
对 M 个独立 null 面板各跑 5 模型种子 → 计 go-rate 的 null 分布 → 每档阈值 k/5 的经验 FPR=P(go-rate≥k/5)。
目标:报出 ≥4/5 对应的 per-cell FPR,证明该阈值受控(而非任意)。DGP 配置同 sandbox_power(可比)。
纯合成,CPU。
"""
import json, numpy as np, yaml
from synth import generate_panel
from graph import build_l2a_graphs, weight_permute_null
from models import rsr_walk_forward
from stats import moving_block_bootstrap_mean

cfg = yaml.safe_load(open("config.yaml"))
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]
N, T = 150, 72; SIG, SY = 0.5, 3.0                 # 同 sandbox_power 量纲(高噪声→现实区间)
M = 24                                              # 独立 null 面板数
MODEL_SEEDS = [1, 2, 3, 4, 5]; NULL_SEEDS = [7, 11]
EP = 12; B = 2000

def ic(panel, adj_fn, sd):
    return rsr_walk_forward(panel, adj_fn, tw, tf, epochs=EP, tgc=False, read_weights=False, seed=sd)[0]

print(f"[go-rate 校准] leak=0 null | RSR-1hop | {M} 面板 × {len(MODEL_SEEDS)} 模型种子 | N={N} T={T}")
go_rates = []
for m in range(M):
    panel = generate_panel(n_stocks=N, n_periods=T, n_clusters=8, n_holders=60, filing_lag=1,
                           leak_strength=0.0, sigma_signal=SIG, sigma_y_idio=SY, seed=100 + m)
    l2a = build_l2a_graphs(panel); Af = l2a["final"]
    nulls = [weight_permute_null(Af, s) for s in NULL_SEEDS]
    hits = 0
    for sd in MODEL_SEEDS:
        icf = ic(panel, lambda t: Af, sd)
        icr = np.mean([ic(panel, (lambda g: (lambda t: g))(nl), sd) for nl in nulls], axis=0)
        n = min(len(icf), len(icr)); d = icf[:n] - icr[:n]
        lo = float(np.percentile(moving_block_bootstrap_mean(d, B=B, seed=sd), 2.5))
        if lo > 0:
            hits += 1
    gr = hits / len(MODEL_SEEDS)
    go_rates.append(gr)
    print(f"  panel {m + 1:>2}: go-rate = {hits}/{len(MODEL_SEEDS)}")

go_rates = np.array(go_rates)
S = len(MODEL_SEEDS)
fpr = {f"{k}/{S}": float(np.mean(go_rates >= k / S)) for k in range(1, S + 1)}
per_seed_fpr = float(go_rates.mean())                # 平均 go 比例 = 单种子经验 FPR
chosen = next((k for k in range(1, S + 1) if np.mean(go_rates >= k / S) <= 0.05), S)
res = dict(design="leak0_null_gorate_calibration", detector="rsr-1hop", M=M,
           model_seeds=MODEL_SEEDS, null_seeds=NULL_SEEDS, N=N, T=T, sigma_signal=SIG, sigma_y_idio=SY,
           per_seed_fpr=per_seed_fpr, fpr_by_threshold=fpr,
           threshold_for_fpr_le_05=f"{chosen}/{S}", gorate_mean=float(go_rates.mean()))
print("\n  per-cell FPR(leak=0) 各阈值：")
for k, v in fpr.items():
    print(f"    go-rate≥{k}: FPR={v:.3f}")
print(f"  单种子经验 FPR≈{per_seed_fpr:.3f} | 满足 FPR≤0.05 的最小阈值 = {chosen}/{S}")
json.dump(res, open("gorate_calibration.json", "w"), indent=2, default=float)
print("已写 gorate_calibration.json")
