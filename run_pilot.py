"""
GTF-Bench Pilot 编排主程序（计划 §6 G2/G3/G4）。

一次运行完成：
  - L2a（13F 共持图）：pit / final / no-graph / 度保持重连 null 四个变体的 walk-forward IC；
    ΔL2a_solo + block-bootstrap CI；G2 存在性检验；G3 图可测性；标签置换 null；跨种子稳健性。
  - L2b（静态本体图）：ΔL2b 应≈0（演示 static≠leaky）。
  - Go/No-Go 决策（含 TOST 等价性判定）+ 一页 memo。

用法：
  python run_pilot.py                          # 默认 leak_strength=0.6 → 应判 GO
  python run_pilot.py --leak-strength 0.0      # 无泄漏 → 应判 NO-GO
  python run_pilot.py --gpu-bench              # 额外跑 GPU 微基准校准预算
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import yaml

from data import load_panel
from graph import build_l2a_graphs, build_l2b_graphs, degree_preserved_rewire
from models import walk_forward_ic, rsr_walk_forward
from stats import diff_ci, tost_equivalence, mde_normal, auto_block_length
from leakage import existence_test, measurability_test
from decision import decide


def sharpe(ls: np.ndarray) -> float:
    return float(ls.mean() / (ls.std() + 1e-12) * np.sqrt(12)) if len(ls) else 0.0


def make_runner(panel, baseline, tw, tf):
    """按 baseline['model'] 分发模型后端，返回 runner(adj_for_period)->(ic,ls)。"""
    if baseline.get("model", "ridge") == "rsr":
        return lambda fn: rsr_walk_forward(panel, fn, train_window=tw, top_frac=tf,
                                           hidden=baseline.get("hidden", 16),
                                           epochs=baseline.get("epochs", 40),
                                           lr=baseline.get("lr", 1e-2),
                                           seq_len=baseline.get("seq_len", 12),
                                           seed=baseline.get("seed", 1),
                                           tgc=baseline.get("tgc", False))
    return lambda fn: walk_forward_ic(panel, fn, tw, tf, baseline.get("ridge_alpha", 1.0))


def variant_ics(l2a, runner):
    rew_adj = degree_preserved_rewire(l2a["final"], seed=7)
    return dict(pit=runner(lambda t: l2a["pit"][t]),
                final=runner(lambda t: l2a["final"]),
                nog=runner(lambda t: None),
                rew=runner(lambda t: rew_adj))


def label_permutation_null(panel, l2a, ridge_alpha, tw, tf, B, seed):
    """打乱每期标签的股票顺序后重算 ΔL2a；应≈0，证明管线本身无泄漏。"""
    rng = np.random.default_rng(seed)
    deltas = []
    base_labels = panel.labels.copy()
    for _ in range(B):
        perm = base_labels.copy()
        for t in range(perm.shape[0]):
            if not np.isnan(perm[t]).any():
                perm[t] = perm[t][rng.permutation(perm.shape[1])]
        panel.labels = perm
        icf, _ = walk_forward_ic(panel, lambda t: l2a["final"], tw, tf, ridge_alpha)
        icp, _ = walk_forward_ic(panel, lambda t: l2a["pit"][t], tw, tf, ridge_alpha)
        n = min(len(icf), len(icp))
        deltas.append(float((icf[:n] - icp[:n]).mean()))
    panel.labels = base_labels
    return dict(mean=float(np.mean(deltas)), std=float(np.std(deltas)), B=B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--leak-strength", type=float, default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--model", choices=["ridge", "rsr", "both"], default="ridge",
                    help="ridge=占位图传播岭回归(快,默认) | rsr=真实RSR复现(torch) | both")
    ap.add_argument("--gpu-bench", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.leak_strength is not None:
        cfg["leak_strength"] = args.leak_strength
    if args.n_seeds is not None:
        cfg["stats"]["n_seeds"] = args.n_seeds
    if args.source is not None:
        cfg["source"] = args.source
    out_dir = args.out or cfg.get("out_dir", ".")

    tw = cfg["eval"]["train_window"]
    tf = cfg["eval"]["top_frac"]
    rsr_cfg = cfg.get("rsr", {})
    def _rsr(name, tgc):
        return {"name": name, "model": "rsr", "tgc": tgc,
                "hidden": rsr_cfg.get("hidden", 16), "epochs": rsr_cfg.get("epochs", 40),
                "lr": rsr_cfg.get("lr", 0.01), "seq_len": rsr_cfg.get("seq_len", 12)}
    if args.model == "ridge":
        baselines = cfg["eval"]["baselines"]
    elif args.model == "rsr":
        baselines = [_rsr("rsr-tgc", rsr_cfg.get("tgc", True))]
    else:  # both：TGC RSR(激进图用法) + 1-hop RSR + ridge 三方对照
        baselines = [_rsr("rsr-tgc", True), _rsr("rsr-1hop", False), cfg["eval"]["baselines"][0]]
    B = cfg["stats"]["bootstrap_B"]
    block = cfg["stats"]["block_len"]
    n_seeds = cfg["stats"]["n_seeds"]
    go_delta = cfg["decision"]["go_ic_delta"]
    tost_delta = cfg["decision"]["tost_delta"]

    print("=" * 78)
    print(f"GTF-Bench Pilot | source={cfg['source']} leak_strength={cfg.get('leak_strength')} "
          f"n_seeds={n_seeds}")
    print("=" * 78)

    # ---- 跨种子收集每基线 ΔL2a 点估计（稳健性）；主种子做 bootstrap/门控/决策 ----
    seed_deltas = {b["name"]: [] for b in baselines}
    primary = None
    for si in range(n_seeds):
        panel = load_panel(cfg, seed=si)
        l2a = build_l2a_graphs(panel)
        per = {}
        for b in baselines:
            v = variant_ics(l2a, make_runner(panel, b, tw, tf))
            n = min(len(v["final"][0]), len(v["pit"][0]))
            seed_deltas[b["name"]].append(float((v["final"][0][:n] - v["pit"][0][:n]).mean()))
            per[b["name"]] = v
        if si == 0:
            primary = (panel, l2a, per)

    # ---- 主种子：bootstrap CI + null floor + 门控 + 决策 ----
    panel, l2a, per = primary
    per_baseline = {}
    report_rows = []
    for b in baselines:
        v = per[b["name"]]
        icp, lsp = v["pit"]; icf, lsf = v["final"]; icn, _ = v["nog"]; icr, _ = v["rew"]
        d_ic = diff_ci(icf, icp, block=block, B=B, seed=1)
        null_floor = diff_ci(icr, icp, block=block, B=B, seed=2)
        per_baseline[b["name"]] = {"delta_ic": d_ic, "null_floor": null_floor}
        report_rows.append((b["name"], d_ic, null_floor,
                            sharpe(lsp), sharpe(lsf),
                            float(np.mean(icp)), float(np.mean(icf))))

    # G2 / G3（用第一个基线的 IC 做 G3）
    existence = existence_test(panel, l2a, B=B, seed=3)
    bA = baselines[0]["name"]
    measurability = measurability_test(per[bA]["final"][0], per[bA]["nog"][0])

    # 标签置换 null（主种子）：固定用岭回归（管线 sanity，与模型无关，避免 RSR 重训昂贵）
    perm = label_permutation_null(panel, l2a, 1.0, tw, tf,
                                  cfg["stats"]["perm_B"], seed=11)

    # TOST 等价性（主种子，第一个基线）
    tost = tost_equivalence(per[bA]["final"][0], per[bA]["pit"][0], delta=tost_delta, block=block, B=B, seed=4)

    # MDE（功效）：用主种子第一个基线的差序列
    icf0, icp0 = per[bA]["final"][0], per[bA]["pit"][0]
    nmin = min(len(icf0), len(icp0))
    dser = icf0[:nmin] - icp0[:nmin]
    mde = mde_normal(nmin, float(dser.std()))

    # L2b：静态本体图，ΔL2b 应≈0（用主基线的模型后端）
    l2b = build_l2b_graphs(panel)
    runner0 = make_runner(panel, baselines[0], tw, tf)
    icf_b, _ = runner0(lambda t: l2b["final"])
    icp_b, _ = runner0(lambda t: l2b["pit"][t])
    nb = min(len(icf_b), len(icp_b))
    delta_l2b = float((icf_b[:nb] - icp_b[:nb]).mean())

    decision = decide(per_baseline, existence, measurability, tost, go_delta)

    # ---------------- 打印报告 ----------------
    print("\n[L2a 主结果] 每基线 ΔL2a_solo = IC(G_final) − IC(G_pit)")
    for name, d_ic, nf, shp, shf, icp_m, icf_m in report_rows:
        across = seed_deltas[name]
        print(f"  {name:16s} ΔIC={d_ic['point']:+.4f} 95%CI[{d_ic['ci_low']:+.4f},{d_ic['ci_high']:+.4f}] "
              f"p={d_ic['p_one_sided']:.3f} | null_floor_CIhi={nf['ci_high']:+.4f} "
              f"| Sharpe pit→final {shp:+.2f}→{shf:+.2f} | 跨{n_seeds}种子ΔIC={np.mean(across):+.4f}±{np.std(across):.4f}")
    print(f"  [block长]≈{report_rows[0][1]['block']}  [MDE@power0.8]={mde:+.4f}（应<观测ΔIC才有功效）")

    print("\n[G2 存在性检验] ΔE 差集边 vs E_pit 边 的未来收益相关性")
    print(f"  ΔE均值={existence.get('mean_delta',0):.3f}  E_pit均值={existence.get('mean_pit',0):.3f}  "
          f"diff={existence.get('diff',0):+.3f} CI[{existence.get('ci_low',0):+.3f},{existence.get('ci_high',0):+.3f}] "
          f"-> {'PASS' if existence.get('passed') else 'fail'}  (|ΔE|={existence.get('n_delta')} |E_pit|={existence.get('n_pit')})")

    print("\n[G3 图可测性] leaked 图 vs no-graph 的 IC 增益")
    print(f"  IC(graph)={measurability['ic_graph']:+.4f} IC(no-graph)={measurability['ic_nograph']:+.4f} "
          f"gain={measurability['gain']:+.4f} -> {'PASS' if measurability['passed'] else 'fail'}")

    print("\n[标签置换 null] ΔL2a 应≈0（管线无泄漏 sanity）")
    print(f"  perm ΔIC = {perm['mean']:+.4f} ± {perm['std']:.4f} (B={perm['B']})")

    print("\n[L2b 对照] 静态本体图 ΔL2b 应≈0（static≠leaky）")
    print(f"  ΔL2b_IC = {delta_l2b:+.5f}")

    print(f"\n[TOST 等价性] 90%CI 落入 ±{tost_delta:.3f} 才主张'等价于无泄漏'")
    print(f"  90%CI[{tost['ci90_low']:+.4f},{tost['ci90_high']:+.4f}] equivalent={tost['equivalent']}")

    print("\n" + "=" * 78)
    print(f"决策：{decision['decision']}")
    print(decision["verdict"])
    print("-" * 78)
    for line in decision["detail_lines"]:
        print(line)
    print("=" * 78)

    # ---------------- 落盘 ----------------
    os.makedirs(out_dir, exist_ok=True)
    results = dict(
        config=dict(source=cfg["source"], leak_strength=cfg.get("leak_strength"), n_seeds=n_seeds),
        per_baseline={k: {"delta_ic": v["delta_ic"], "null_floor": v["null_floor"]} for k, v in per_baseline.items()},
        across_seed={k: dict(mean=float(np.mean(v)), std=float(np.std(v))) for k, v in seed_deltas.items()},
        existence=existence, measurability=measurability, perm_null=perm,
        delta_l2b=delta_l2b, tost=tost, mde=mde, decision=decision,
    )
    with open(os.path.join(out_dir, "pilot_results.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)

    memo = f"""# GTF-Bench Pilot Memo

- 数据源：{cfg['source']}  leak_strength={cfg.get('leak_strength')}  种子数={n_seeds}
- **决策：{decision['decision']}**
- 判语：{decision['verdict']}

## 关键数字（主种子，第一基线 {bA}）
- ΔL2a_solo(rank-IC) = {per_baseline[bA]['delta_ic']['point']:+.4f} \
95%CI[{per_baseline[bA]['delta_ic']['ci_low']:+.4f}, {per_baseline[bA]['delta_ic']['ci_high']:+.4f}]
- null floor CI上界 = {per_baseline[bA]['null_floor']['ci_high']:+.4f}（观测须高于此）
- G2 存在性：{'PASS' if existence.get('passed') else 'fail'}（diff={existence.get('diff',0):+.3f}）
- G3 可测性：{'PASS' if measurability['passed'] else 'fail'}（gain={measurability['gain']:+.4f}）
- 标签置换 null：{perm['mean']:+.4f}±{perm['std']:.4f}（应≈0）
- L2b 静态图 ΔL2b：{delta_l2b:+.5f}（应≈0，static≠leaky）
- MDE@power0.8：{mde:+.4f}

## 下一步
- GO → 投入全量 PIT 引擎（W3 起）。
- NO-GO(等价) → 走制品贡献路线（taxonomy+双版本数据集为主贡献）。
- NO-GO(功效不足) → 扩池到 Russell 1000 全量或延长测试期后重跑本 pilot。
"""
    with open(os.path.join(out_dir, "pilot_memo.md"), "w") as f:
        f.write(memo)
    print(f"\n已写出 {out_dir}/pilot_results.json 与 {out_dir}/pilot_memo.md")

    if args.gpu_bench:
        from models import torch_gcn_microbench
        print("\n[GPU 微基准]")
        print(" ", torch_gcn_microbench())


if __name__ == "__main__":
    main()
