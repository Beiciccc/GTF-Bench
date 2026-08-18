"""
G1 功效分析（计划 §6 G1；红队 red_1/red_3 明确要求前置到 Pilot 之前）。

目的（纯模拟，不需真实数据）：在投入数据工程黑洞前，回答
  "给定设计（N 股 × T 测试期 × real-switch 掩码留存率 × IC 序列自相关 ρ），
   ΔL2a_solo 的最小可检出效应 MDE(α=0.05, power=0.8) 是多少？
   够不够检出预期效应？不够要扩池到多大 N / 多长 T？"

为什么必须做：red_1 指出——45 天披露滞后 + 13F 季频 → real-switch 掩码后真正"有差异"
的月份可能只剩十几个，加上 walk-forward 自相关压低有效样本量 n_eff，ΔL2a 的 CI 天然极宽。
若 MDE > GO 阈值(0.01)，则 Pilot 的 NO-GO 本质是功效不足而非真无效应 —— 必须提前知道并扩池。

两条腿：
  (A) 解析 MDE：(z_{1-α}+z_{power}) · sd(ΔIC_t) / sqrt(n_eff)，n_eff = T·(1-ρ)/(1+ρ)。
  (B) 蒙特卡洛功效：模拟 AR(1) 的 ΔIC_t 序列，跑与 Pilot **完全相同**的 moving-block
      bootstrap 单边检验，重复 R 次，拒绝率 = 经验功效。
噪声模型 sd(ΔIC_t)=k/sqrt(N) 的常数 k 与自相关 ρ 由 Pilot 管线在 leak=0 下**自校准**。
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import yaml
from scipy.stats import norm

from synth import generate_panel
from models import walk_forward_ic
from stats import moving_block_bootstrap_mean


# ---------------- 噪声模型自校准（从 Pilot 管线，leak=0） ----------------
def calibrate(cfg, N_list=(150, 300, 600), seeds=(0, 1, 2)):
    """在 leak=0 下实测每期 ΔIC 的 sd 随 N 的标度，拟合 sd=k/sqrt(N)，并测 lag-1 自相关 ρ。"""
    s = cfg.get("synthetic", {})
    tw = cfg["eval"]["train_window"]
    tf = cfg["eval"]["top_frac"]
    alpha_ridge = cfg["eval"]["baselines"][0]["ridge_alpha"]
    sds, rhos = {}, []
    for N in N_list:
        per_seed = []
        for sd_seed in seeds:
            panel = generate_panel(n_stocks=N, n_periods=s.get("n_periods", 96),
                                   n_clusters=s.get("n_clusters", 8),
                                   n_holders=s.get("n_holders", 60),
                                   filing_lag=s.get("filing_lag", 1),
                                   leak_strength=0.0, seed=sd_seed)
            from graph import build_l2a_graphs
            l2a = build_l2a_graphs(panel)
            icf, _ = walk_forward_ic(panel, lambda t: l2a["final"], tw, tf, alpha_ridge)
            icp, _ = walk_forward_ic(panel, lambda t: l2a["pit"][t], tw, tf, alpha_ridge)
            n = min(len(icf), len(icp))
            d = icf[:n] - icp[:n]
            per_seed.append(d.std())
            dm = d - d.mean()
            denom = (dm * dm).sum()
            if denom > 0:
                rhos.append(float((dm[:-1] * dm[1:]).sum() / denom))
        sds[N] = float(np.mean(per_seed))
    # 拟合 sd = k / sqrt(N)  =>  k = mean(sd * sqrt(N))
    k = float(np.mean([sds[N] * np.sqrt(N) for N in N_list]))
    rho = float(np.clip(np.mean(rhos) if rhos else 0.0, -0.5, 0.95))
    return dict(k=k, rho=rho, sds=sds, N_list=list(N_list))


def sd_dIC(N, k):
    return k / np.sqrt(N)


def n_eff(T, rho):
    return max(1.0, T * (1.0 - rho) / (1.0 + rho))


def mde_analytic(N, T_masked, rho, k, alpha=0.05, power=0.8):
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    return float(z * sd_dIC(N, k) / np.sqrt(n_eff(T_masked, rho)))


# ---------------- 蒙特卡洛功效（与 Pilot 同款 bootstrap 单边检验） ----------------
def simulate_ar1(mean, sd, rho, T, rng):
    e = np.zeros(T)
    innov = sd * np.sqrt(max(1e-9, 1 - rho ** 2))
    for t in range(1, T):
        e[t] = rho * e[t - 1] + innov * rng.standard_normal()
    return mean + e


def mc_power(true_effect, N, T_masked, rho, k, alpha=0.05, R=300, B=400, seed=0):
    """模拟 ΔIC_t 序列并跑 moving-block bootstrap 单边检验，返回经验功效（拒绝 H0:Δ≤0 的比例）。"""
    rng = np.random.default_rng(seed)
    sd = sd_dIC(N, k)
    rej = 0
    for r in range(R):
        d = simulate_ar1(true_effect, sd, rho, int(round(T_masked)), rng)
        boot = moving_block_bootstrap_mean(d, B=B, seed=int(rng.integers(1e9)))
        ci_low = np.percentile(boot, 2.5)
        if ci_low > 0:                      # 与 Pilot G4 判据一致：95%CI 下界>0
            rej += 1
    return rej / R


def min_N_for_target(target, T_masked, rho, k, alpha=0.05, power=0.8, N_cap=5000):
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    N_need = (z * k / (target * np.sqrt(n_eff(T_masked, rho)))) ** 2
    return float(min(N_need, N_cap)), bool(N_need <= N_cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--target", type=float, default=0.01, help="GO 阈值 / 想检出的效应量")
    ap.add_argument("--assumed-effect", type=float, default=0.02, help="文献先验的真实 ΔL2a 效应")
    ap.add_argument("--mask", type=float, nargs="+", default=[1.0, 0.5, 0.3, 0.15],
                    help="real-switch 掩码留存率（45 天滞后+季频 → 真有差异的月份占比）")
    ap.add_argument("--N", type=int, nargs="+", default=[150, 300, 500, 1000])
    ap.add_argument("--T", type=int, default=72, help="掩码前的测试期数")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--k", type=float, default=None, help="手动指定噪声常数（跳过校准）")
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    alpha, power = 0.05, 0.8

    print("=" * 80)
    print("G1 功效分析 | 纯模拟，不需真实数据 | 目标 MDE<%.3f, power=%.2f, α=%.2f" % (args.target, power, alpha))
    print("=" * 80)

    if args.k is not None:
        k, rho = args.k, (args.rho if args.rho is not None else 0.2)
        print(f"[噪声模型] 手动指定 k={k:.4f}, ρ={rho:.3f}")
    elif args.no_calibrate:
        k, rho = 0.45, 0.2
        print(f"[噪声模型] 默认先验 k={k:.4f}, ρ={rho:.3f}（建议用 --calibrate 从管线实测）")
    else:
        print("[噪声模型] 从 Pilot 管线自校准中（leak=0，多 N 多种子）...")
        cal = calibrate(cfg)
        k, rho = cal["k"], cal["rho"]
        if args.rho is not None:
            rho = args.rho
        print(f"  实测 sd(ΔIC)@N: " + "  ".join(f"N={N}:{cal['sds'][N]:.4f}" for N in cal["N_list"]))
        print(f"  拟合 sd(ΔIC)=k/sqrt(N), k={k:.4f}; lag-1 自相关 ρ={rho:.3f}")

    # ---- MDE 网格（解析） ----
    print(f"\n[MDE 网格]（测试期 T={args.T}，掩码后 T_eff=T·mask）  单元格=MDE，<{args.target} 标 ✓")
    header = "  mask\\N  " + "".join(f"{N:>9d}" for N in args.N)
    print(header)
    grid = {}
    for m in args.mask:
        Tm = args.T * m
        row = f"  {m:<6.2f}  "
        for N in args.N:
            mde = mde_analytic(N, Tm, rho, k, alpha, power)
            grid[(m, N)] = mde
            mark = "✓" if mde < args.target else " "
            row += f"{mde:>8.4f}{mark}"
        print(row)

    # ---- 蒙特卡洛功效（在 assumed-effect 下）----
    print(f"\n[蒙特卡洛功效]（真实效应假设 = {args.assumed_effect:+.3f}，与 Pilot 同款 bootstrap 检验）")
    print(header)
    powers = {}
    for m in args.mask:
        Tm = args.T * m
        row = f"  {m:<6.2f}  "
        for N in args.N:
            p = mc_power(args.assumed_effect, N, Tm, rho, k, alpha=alpha, R=300, B=400,
                         seed=int(1000 * m) + N)
            powers[(m, N)] = p
            mark = "✓" if p >= power else " "
            row += f"{p:>8.2f}{mark}"
        print(row)

    # ---- 基线诊断 + 扩池建议 ----
    base_N = args.N[0]
    print("\n" + "-" * 80)
    print("基线诊断与扩池建议：")
    for m in args.mask:
        Tm = args.T * m
        mde = mde_analytic(base_N, Tm, rho, k, alpha, power)
        Nneed, feasible = min_N_for_target(args.target, Tm, rho, k, alpha, power)
        verdict = "功效足够" if mde < args.target else "功效不足 → 需扩池/延长测试期"
        nn = f"需 N≈{int(np.ceil(Nneed))}" + ("" if feasible else "（>5000，单靠扩池不够，需同时延长 T）")
        print(f"  掩码留存={m:.2f}: 基线(N={base_N},T_eff={Tm:.0f}) MDE={mde:.4f} -> {verdict}；达 MDE<{args.target} {nn}")

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Ngrid = np.linspace(min(args.N), max(args.N), 60)
        plt.figure(figsize=(7, 4.5))
        for m in args.mask:
            Tm = args.T * m
            y = [mde_analytic(N, Tm, rho, k, alpha, power) for N in Ngrid]
            plt.plot(Ngrid, y, label=f"mask={m:.2f} (T_eff={Tm:.0f})")
        plt.axhline(args.target, ls="--", c="k", lw=1, label=f"GO threshold {args.target}")
        plt.xlabel("Universe size N"); plt.ylabel("MDE (delta-L2a_solo, rank-IC)")
        plt.title(f"G1 power analysis: MDE vs N (rho={rho:.2f}, k={k:.3f}, power={power})")
        plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
        fig_path = os.path.join(args.out, "g1_mde_curves.png")
        plt.savefig(fig_path, dpi=130)
        print(f"\n已写出功效曲线图: {fig_path}")
    except Exception as e:
        print(f"\n(绘图跳过: {e})")

    # ---- 落盘 ----
    res = dict(k=k, rho=rho, target=args.target, assumed_effect=args.assumed_effect,
               T=args.T, mask=args.mask, N=args.N,
               mde_grid={f"m{m}_N{N}": grid[(m, N)] for m in args.mask for N in args.N},
               power_grid={f"m{m}_N{N}": powers[(m, N)] for m in args.mask for N in args.N})
    with open(os.path.join(args.out, "g1_power.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    print(f"已写出 {args.out}/g1_power.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
