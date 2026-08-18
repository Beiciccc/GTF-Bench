"""
G1 真实输入估计器：从真实 SEC 13F 数据算出 G1 功效分析需要的关键先验，
最重要的是 **real-switch 掩码留存率 mask_retention** —— 即 PIT 共持图与末期快照共持图
"真的不同"的边占比。它决定 Pilot 在 N=150 下有没有功效（见 g1_power.py / 实施方案 §6 G1）。

输出（真实数字）：
  1) 披露滞后分布（FILING_DATE − PERIODOFREPORT）：决定 PIT 图在月度 rebalance 时有多"陈旧"。
  2) amendment / confidential 发生率。
  3) 跨季共持图边变化率 → mask_retention 估计（末期快照 vs 历史季）。
  4) 直接打印建议的 `python g1_power.py --mask ...` 命令。

用法（需 ≥2 个季度 tag，按时间顺序；最后一个=末期快照）：
  python g1_metadata.py --tags 01sep2025-30nov2025 01dec2025-28feb2026 --topn 300
  python g1_metadata.py --list        # 列出 SEC 当前可用 tag
"""
from __future__ import annotations
import argparse, json, os, re, glob
import numpy as np
import sec13f
from graph import edge_set

_MON = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
        'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12}


def _tag_sortkey(tag: str):
    m = re.match(r'(\d{4})q(\d)', tag)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.match(r'01([a-z]{3})(\d{4})', tag)
    if m:
        return (int(m.group(2)), _MON[m.group(1)] / 3.0)
    return (9999, 9)


def discover_cached_tags(cache: str) -> list[str]:
    """枚举缓存目录里的全部 <tag>_form13f.zip 并按时间排序。"""
    tags = [os.path.basename(p).replace("_form13f.zip", "")
            for p in glob.glob(os.path.join(cache, "*_form13f.zip"))]
    return sorted(tags, key=_tag_sortkey)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", help="按时间顺序的数据集 tag；最后一个为末期快照。不给则自动用缓存里全部季度")
    ap.add_argument("--topn", type=int, default=300, help="universe = 末期季 top-N 最常被持有的 CUSIP")
    ap.add_argument("--edge-q", type=float, default=0.9, help="共持图边阈值分位")
    ap.add_argument("--cache", default="sec13f_cache")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    if args.list:
        print("SEC 当前可用 13F 数据集 tag（逆序）:")
        for t in sec13f.list_dataset_tags()[:16]:
            print("  ", t)
        return

    tags = args.tags or discover_cached_tags(args.cache)
    assert len(tags) >= 2, f"至少需 2 季（缓存 {args.cache} 里发现 {len(tags)} 季）"
    print(f"使用 {len(tags)} 季（{tags[0]} … {tags[-1]}）")
    print("=" * 80)
    print("G1 真实输入估计 | SEC 13F | tags:", tags, "| universe top-%d" % args.topn)
    print("=" * 80)

    # 末期季先定 universe（top-N 最常被持有 CUSIP），其余季沿用同一 universe
    last = sec13f.load_quarter(tags[-1], args.cache, universe_topn=args.topn)
    universe = sorted(last["universe"])
    quarters = {tags[-1]: last}
    for t in tags[:-1]:
        quarters[t] = sec13f.load_quarter(t, args.cache, universe=set(universe))

    # ---- 1) 披露滞后 + 2) amendment/confidential ----
    print("\n[1/2 披露滞后与 amendment（各季真实）]")
    for t in tags:
        m = quarters[t]["meta"]
        print(f"  {t}: 申报数={m['n_submissions']} 滞后 p50={m['lag_p50']:.0f}天 p90={m['lag_p90']:.0f}天 "
              f"max={m['lag_max']:.0f} | amendment率={m['amend_rate']*100:.1f}% | "
              f"filers={m['n_filers']} stocks={m['n_stocks']}")

    # ---- 3) 跨季共持图边变化 → mask_retention ----
    print("\n[3 共持图边变化率 → mask_retention]")
    adjs = {t: sec13f.coholding_adj(quarters[t]["holdings"], universe) for t in tags}
    esets = {t: edge_set(adjs[t], q=args.edge_q) for t in tags}
    E_final = esets[tags[-1]]
    print(f"  末期季 {tags[-1]}: |E_final|={len(E_final)} (阈值 q={args.edge_q})")
    retentions = []
    for t in tags[:-1]:
        Eq = esets[t]
        union = E_final | Eq
        sym = E_final ^ Eq
        jac_dist = len(sym) / max(1, len(union))             # 对称差/并 = 变化比例
        dE = E_final - Eq                                     # 末期才出现的"未来边"
        frac_future = len(dE) / max(1, len(E_final))
        retentions.append(jac_dist)
        print(f"  vs {t}: |E_q|={len(Eq)} 变化比例(Jaccard距离)={jac_dist:.3f} "
              f"末期新增边占比 ΔE/E_final={frac_future:.3f}")

    one_step = float(np.mean(retentions))
    # 多季外推：从历史季到末期的累计变化 ≥ 1 步变化；给区间提示
    print(f"\n  1 步(相邻可比)平均变化比例 ≈ {one_step:.3f}")
    print(f"  注：full-window 中早期季到末期的累计变化更大，mask_retention 实际落在 "
          f"[{one_step:.2f}, {min(0.95, one_step*2.5):.2f}] 区间（取决于回看长度）。")

    # ---- 4) 喂给 g1_power 的建议 ----
    lo = round(one_step, 2)
    hi = round(min(0.95, one_step * 2.5), 2)
    masks = sorted({max(0.1, lo), round((lo + hi) / 2, 2), hi})
    print("\n[建议] 把真实掩码留存率代入 G1 功效分析：")
    print(f"  python g1_power.py --mask {' '.join(str(m) for m in masks)} --N 150 300 500 1000 --target 0.01")
    print("  （MDE<0.01 标 ✓ 的最小 N 即为 Pilot 所需股票池规模；据此决定是否扩到 Russell 1000）")

    out = dict(tags=tags, topn=args.topn, edge_q=args.edge_q,
               lag={t: {k: quarters[t]["meta"][k] for k in ("lag_p50", "lag_p90", "lag_max", "amend_rate")} for t in tags},
               one_step_change=one_step, suggested_mask=masks,
               n_universe=len(universe), e_final=len(E_final))
    with open(f"{args.out}/g1_metadata.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n已写出 {args.out}/g1_metadata.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
