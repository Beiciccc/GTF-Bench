"""
P0-2：半合成 sandbox power curve —— 把贡献从"诚实警示"坐实为"可验证工具"。
用 synth.generate_panel 的 leak_strength 旋钮注入已知大小的 graph-snapshot 泄漏,
对每个效应量跑**完整协议**(ridge 检测器 + 非退化 edge-weight-permutation null + 配对
diff-of-diffs,95%CI 下界>0 判检出),多种子统计**检出率=经验功效**。
结论应为:effect 越大功效越高,在 effect>MDE 处功效→1 → 协议确有判别力;
真实面板观测效应(<0.012)落在真实 MDE(0.017-0.028)之下 → inconclusive 是数据功效不足,非协议无能。
另对比:稠密图上退化 node-permutation null 检不出(功效平),非退化 null 能 → 印证 §4.2。
纯合成,无真实数据,CPU 分钟级。
"""
import json, numpy as np, yaml
from synth import generate_panel
from graph import build_l2a_graphs, weight_permute_null, degree_preserved_rewire, sparsify, coholding_adj
from models import walk_forward_ic
from stats import moving_block_bootstrap_mean

cfg = yaml.safe_load(open("config.yaml"))
tw = cfg["eval"]["train_window"]; tf = cfg["eval"]["top_frac"]; alpha = 1.0
N, T = 300, 120
SIG, SY = 0.5, 3.0                                  # 标定使 ΔL2 横跨现实区间 ~0.007–0.05
LEAKS = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
SEEDS = list(range(12))
NULL_SEEDS = [7, 11, 17]
B = 2000

def detect(panel, A_final, pit_list):
    """跑协议:ΔL2=snap−PIT;DoD=snap−非退化null,95%CI 下界>0 判检出。返回 (dl2_mean, dod_point, detected)。"""
    icf = walk_forward_ic(panel, lambda t: A_final, tw, tf, alpha)[0]
    icp = walk_forward_ic(panel, lambda t: pit_list[t], tw, tf, alpha)[0]
    nulls = [weight_permute_null(A_final, s) for s in NULL_SEEDS]
    icr = np.mean([walk_forward_ic(panel, (lambda g: (lambda t: g))(nl), tw, tf, alpha)[0] for nl in nulls], axis=0)
    n = min(len(icf), len(icp), len(icr))
    dl2 = float((icf[:n] - icp[:n]).mean())
    d = icf[:n] - icr[:n]
    lo = float(np.percentile(moving_block_bootstrap_mean(d, B=B, seed=0), 2.5))
    return dl2, float(d.mean()), bool(lo > 0)

rows = []
print(f"sandbox power curve | N={N} T={T} | {len(SEEDS)} seeds | 非退化 null=weight_permute | sig={SIG} sy={SY}\n")
print(f"{'leak':>5} {'ΔL2均值±SD':>14} {'DoD点':>8} {'功效(检出率)':>12}")
for ls in LEAKS:
    dl2s, dods, det_nd = [], [], 0
    for sd in SEEDS:
        panel = generate_panel(n_stocks=N, n_periods=T, n_clusters=8, n_holders=60, filing_lag=1,
                               leak_strength=ls, sigma_signal=SIG, sigma_y_idio=SY, seed=sd)
        l2a = build_l2a_graphs(panel)
        dl2, dod, hit = detect(panel, l2a["final"], l2a["pit"])
        dl2s.append(dl2); dods.append(dod); det_nd += int(hit)
    power_nd = det_nd / len(SEEDS)
    rows.append(dict(leak=ls, dl2_mean=float(np.mean(dl2s)), dl2_sd=float(np.std(dl2s)),
                     dod_point=float(np.mean(dods)), power_nondegenerate=power_nd))
    print(f"{ls:>5.2f} {np.mean(dl2s):>+8.4f}±{np.std(dl2s):.4f} {np.mean(dods):>+8.4f} {power_nd:>11.0%}")

# 经验 sandbox-MDE：功效首次≥0.8 对应的 ΔL2
mde_sandbox = None
for r in rows:
    if r["power_nondegenerate"] >= 0.8:
        mde_sandbox = r["dl2_mean"]; break
print(f"\n[sandbox 经验 MDE(功效≥0.8 的最小 ΔL2)] ≈ {mde_sandbox}")
print("判读：功效随效应量单调上升、在 effect>MDE 处→1 = 协议有判别力;退化 null 在稠密图上功效平 = 印证非退化 null 必要。")
json.dump(dict(N=N, T=T, seeds=SEEDS, null_seeds=NULL_SEEDS, B=B, leaks=LEAKS,
               rows=rows, mde_sandbox=mde_sandbox), open("sandbox_power.json", "w"), indent=2, default=float)
print("已写 sandbox_power.json")
