"""
Go/No-Go 决策（计划 §6 G4）。
GO 需同时满足（对至少一个基线）：
  (1) ΔL2a_solo(rank-IC) 点估计 ≥ go_ic_delta（默认 0.01）
  (2) 95% CI 下界 > 0
  (3) 观测 ΔL2a 点估计 > 度保持重连 null floor 的 CI 上界（高于 null，而非高于 0）
  (4) G2 存在性检验通过（ΔE 边携带更高未来收益相关性）
  (5) G3 图可测性通过（leaked 图相对 no-graph 有增益）
否则 NO-GO；并用 TOST 判定 NO-GO 属于"等价于无泄漏（可发表负结论）"还是"功效不足/不确定"。
"""
from __future__ import annotations


def decide(per_baseline: dict, existence: dict, measurability: dict,
           tost: dict, go_ic_delta: float = 0.01) -> dict:
    reasons, go_baselines = [], []
    for name, r in per_baseline.items():
        ci = r["delta_ic"]
        null = r["null_floor"]
        c1 = ci["point"] >= go_ic_delta
        c2 = ci["ci_low"] > 0
        c3 = ci["point"] > null["ci_high"]
        ok = c1 and c2 and c3 and existence.get("passed", False) and measurability.get("passed", False)
        reasons.append(
            f"  [{name}] ΔL2a_IC={ci['point']:+.4f} (95%CI[{ci['ci_low']:+.4f},{ci['ci_high']:+.4f}]) "
            f"| ≥{go_ic_delta}:{c1} CI>0:{c2} >null({null['ci_high']:+.4f}):{c3} -> {'PASS' if ok else 'fail'}"
        )
        if ok:
            go_baselines.append(name)

    if go_baselines:
        decision = "GO"
        verdict = (f"主卖点成立：{go_baselines} 上 graph-snapshot 泄漏产生统计可检出的独立虚高。"
                   f"投入全量 PIT 引擎。")
    else:
        if tost.get("equivalent", False):
            decision = "NO-GO (可发表负结论)"
            verdict = ("等价性检验通过：泄漏被披露滞后稀释（末期≈动态版）。"
                       "走制品贡献路线，把 taxonomy+双版本数据集作为主贡献。")
        else:
            decision = "NO-GO (功效不足/不确定)"
            verdict = ("既不能拒绝 H0、也不能主张等价 —— 功效不足。"
                       "需扩池(Russell 1000 全量)或延长测试期；勿把'CI 跨0'包装成负结论。")

    return dict(decision=decision, verdict=verdict, go_baselines=go_baselines,
                gate_existence=existence.get("passed", False),
                gate_measurability=measurability.get("passed", False),
                tost_equivalent=tost.get("equivalent", False),
                detail_lines=reasons)
