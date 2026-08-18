"""
数据加载层：synthetic（默认，开箱即跑）或 real（真实 SEC 13F 共持图 + OpenFIGI 映射 + 可插拔价格）。

真实路径 load_real_panel 的现状（沙箱已验证部分）：
  ✅ 真实：13F 持仓→PIT/末期共持图（sec13f）、CUSIP→ticker（OpenFIGI，已验证可达）。
  ⚙️ 可插拔：价格/收益/标签。沙箱内 Stooq 被 JS 反爬挡住、无 WRDS，故默认用"结构对齐合成价格"
     （标签对齐真实末期共持图的社区结构 → 让全链在真实图上跑通，ΔL2 反映真实图跨季差异）；
     真实价格用 price_source='csv'（本机预存）或 'yfinance'（本机安装）。
  ⚠️ 默认价格为合成结构价 → 跑出的 ΔL2 只验证管线与真实图结构，不是真实 alpha 结论。
"""
from __future__ import annotations
import json, time, urllib.request
import numpy as np
import pandas as pd
from synth import generate_panel, Panel


def load_panel(cfg: dict, seed: int = 0) -> Panel:
    src = cfg.get("source", "synthetic")
    if src == "synthetic":
        s = cfg.get("synthetic", {})
        return generate_panel(
            n_stocks=s.get("n_stocks", 150), n_periods=s.get("n_periods", 96),
            n_clusters=s.get("n_clusters", 8), n_holders=s.get("n_holders", 60),
            filing_lag=s.get("filing_lag", 1),
            leak_strength=cfg.get("leak_strength", s.get("leak_strength", 0.6)), seed=seed)
    elif src == "real":
        return load_real_panel(cfg, seed)
    raise ValueError(f"未知 source: {src}")


# ---------------- OpenFIGI CUSIP->ticker（真实，已验证可达） ----------------
def openfigi_map(cusips, api_key: str | None = None, batch: int = 10, pause: float = 2.5) -> dict:
    """批量解析 CUSIP->ticker。无 key 时限速（≤25 req/min），故 batch=10 + 间隔。"""
    out = {}
    cusips = list(cusips)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-OPENFIGI-APIKEY"] = api_key
        batch, pause = 100, 0.3
    for i in range(0, len(cusips), batch):
        chunk = cusips[i:i + batch]
        body = json.dumps([{"idType": "ID_CUSIP", "idValue": c} for c in chunk]).encode()
        req = urllib.request.Request("https://api.openfigi.com/v3/mapping", data=body,
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                res = json.load(r)
            for c, item in zip(chunk, res):
                d = item.get("data") if isinstance(item, dict) else None
                if d:
                    out[c] = d[0].get("ticker")
        except Exception as e:
            print(f"  [OpenFIGI warn] batch {i}: {e}")
        if i + batch < len(cusips):
            time.sleep(pause)
    return out


# ---------------- 真实共持图社区（用于结构对齐合成价格） ----------------
def _community_partition(A: np.ndarray):
    import networkx as nx
    G = nx.from_numpy_array(A)
    comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
    part = np.zeros(A.shape[0], dtype=int)
    for k, c in enumerate(comms):
        for i in c:
            part[i] = k
    return part, max(1, len(comms))


def _structuralize(base: Panel, partition, K, seed=0):
    """让标签与关键特征对齐给定社区划分（来自真实末期共持图）。"""
    rng = np.random.default_rng(seed)
    T, N, _ = base.features.shape
    g = rng.normal(0, 1.0, size=(T, K))
    labels = np.full((T, N), np.nan)
    for t in range(T - 1):
        labels[t] = g[t, partition] + rng.normal(0, 0.5, size=N)
    feats = base.features.copy()
    for t in range(T):
        feats[t, :, 0] = g[t, partition] + rng.normal(0, 5.0, size=N)  # 可被图去噪的弱信号
    base.labels = labels
    base.features = feats
    return base


# ---------------- 价格 provider（真实价格走这里） ----------------
def _prices_yfinance(tickers, start, end):
    """yfinance 月度复权收益（免费，无 token）。返回 DataFrame[月份 × ticker]（pct_change）。
    survivorship 注意：yfinance 基本只有仍在交易的票，已退市票会缺列 → 由调用方按覆盖率处理。"""
    import yfinance as yf
    valid = list(dict.fromkeys([t for t in tickers if t]))         # 去重保序
    # Yahoo 的 class share 用 '-' 不用 '/'（如 BRK/B->BRK-B）；查询用规范名，返回列名映射回原始
    y2orig = {}
    for t in valid:
        y = t.replace("/", "-").replace(".", "-")
        y2orig.setdefault(y, t)
    yqs = list(y2orig.keys())
    df = yf.download(yqs, start=start, end=end, interval="1mo",
                     auto_adjust=True, progress=False, threads=True)
    if df is None or len(df) == 0:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        lv0 = df.columns.get_level_values(0)
        close = df["Close"] if "Close" in lv0 else df.xs("Close", axis=1, level=-1)
    else:                                                          # 单票
        close = df[["Close"]]; close.columns = yqs[:1]
    close = close.reindex(columns=yqs).rename(columns=y2orig)      # 列名映射回原始 ticker
    rets = close.pct_change().iloc[1:]                             # 月度收益，丢首行 NaN
    return rets


def _prices_csv(tickers, csv_dir, start=None, end=None):
    """本机预存 CSV（每 ticker 一个 <TICKER>.csv，含 Date,Close）→ 月度收益 DataFrame。"""
    import glob, os
    frames = {}
    for t in [x for x in tickers if x]:
        fp = os.path.join(csv_dir, f"{t}.csv")
        if not os.path.exists(fp):
            continue
        s = pd.read_csv(fp, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        frames[t] = s.resample("MS").last()
    if not frames:
        raise FileNotFoundError(f"{csv_dir} 下未找到任何 <TICKER>.csv")
    close = pd.DataFrame(frames)
    if start:
        close = close[close.index >= pd.Timestamp(start)]
    if end:
        close = close[close.index <= pd.Timestamp(end)]
    return close.pct_change().iloc[1:]


def _features_labels(R: np.ndarray):
    """从月度收益矩阵 [T,N] 造特征 [T,N,3]=(mom1,mom3,vol6) 与标签 [T,N]=次月收益。
    特征严格只用 t 前信息；NaN 以 0 填充（pilot 简化，真实分析应按掩码处理）。"""
    # 清洗：inf（pct_change 遇 ~0 价/拆股）与 >300% 月收益（数据 artifact）→ 视为缺失
    R = np.where(np.isfinite(R) & (np.abs(R) <= 3.0), R, np.nan)
    T, N = R.shape
    Rf = np.nan_to_num(R)
    feats = np.zeros((T, N, 3))
    for t in range(T):
        feats[t, :, 0] = Rf[t - 1] if t >= 1 else 0.0
        feats[t, :, 1] = Rf[max(0, t - 3):t].sum(axis=0) if t >= 1 else 0.0
        feats[t, :, 2] = Rf[max(0, t - 6):t].std(axis=0) if t >= 2 else 0.0
    labels = np.full((T, N), np.nan)
    labels[:-1] = R[1:]                                            # 次月收益（未来）
    return feats, labels


def _quarter_avail(sub) -> "pd.Timestamp":
    """该季 13F 的'可获得日'≈申报日中位数（真实 PIT：图在多数 filer 申报后才可用）。"""
    return sub["FILING_DATE"].median()


def load_real_panel(cfg: dict, seed: int = 0) -> Panel:
    import os, pickle, hashlib
    import sec13f
    from sec13f import coholding_adj
    rc = cfg.get("real", {})
    topn = rc.get("universe_topn", 300)
    cache = rc.get("cache", "sec13f_cache")
    price_source = rc.get("price_source", "synthetic_structural")
    tags = rc.get("tags")
    if not tags:                            # 不给则自动发现缓存里全部季度（按时间排序）
        from g1_metadata import discover_cached_tags
        tags = discover_cached_tags(cache)
    tags = [t for t in tags if t not in set(rc.get("exclude", []))]   # 可排除 2013q2 等异常季
    assert len(tags) >= 2, f"real.tags 不足（{len(tags)}）"

    # Panel 磁盘缓存：相同 (tags/topn/价格源/覆盖率/seed) 直接复用，避免重复解析 50+ 季
    _seed = seed if price_source == "synthetic_structural" else "real"
    key = hashlib.md5(repr((tags, topn, price_source, rc.get("min_coverage", 0.6), _seed)).encode()).hexdigest()[:12]
    pkl = os.path.join(cache, f"panel_{key}.pkl")
    if os.path.exists(pkl) and not rc.get("rebuild"):
        print(f"[load_real_panel] 复用缓存 Panel: {pkl}")
        with open(pkl, "rb") as f:
            return pickle.load(f)

    # 1) 真实持仓 + universe（末期季 top-N） + 各季真实共持图与可获得日
    last = sec13f.load_quarter(tags[-1], cache, universe_topn=topn)
    universe = sorted(last["universe"])
    quarters = {tags[-1]: last}
    for t in tags[:-1]:
        quarters[t] = sec13f.load_quarter(t, cache, universe=set(universe))
    Q = [coholding_adj(quarters[t]["holdings"], universe) for t in tags]
    avail = [_quarter_avail(quarters[t]["submissions"]) for t in tags]
    A_final_full = Q[-1]

    # 2) CUSIP->ticker（真实，OpenFIGI）；真实价格路径必须有 ticker
    need_tickers = price_source in ("yfinance", "csv")
    c2t = openfigi_map(universe, api_key=rc.get("openfigi_key")) if (rc.get("map_tickers", True) or need_tickers) else {}

    # 3) 价格 + 真实日历 + 按可获得性映射 PIT 图
    if price_source == "synthetic_structural":
        T = cfg.get("synthetic", {}).get("n_periods", 96)
        base = generate_panel(n_stocks=len(universe), n_periods=T, leak_strength=0.0, seed=seed)
        part, K = _community_partition(A_final_full)
        base = _structuralize(base, part, K, seed=seed)
        returns, features, labels = base.returns, base.features, base.labels
        A_final, A_pit = A_final_full, [Q[min(len(Q) - 1, int(m / max(1, T) * len(Q)))] for m in range(T)]
        keep = list(range(len(universe)))
        price_note = "synthetic_structural（合成结构价；验证管线+真实图结构，非真实alpha）"
        dates = np.arange(T)
    else:
        import pandas as pd
        tickers = [c2t.get(c) for c in universe]
        start = (min(avail) - pd.DateOffset(months=10)).strftime("%Y-%m-%d")
        end = (max(avail) + pd.DateOffset(months=2)).strftime("%Y-%m-%d")
        if price_source == "yfinance":
            rets = _prices_yfinance(tickers, start, end)
        elif price_source == "csv":
            rets = _prices_csv(tickers, rc.get("csv_dir", "prices_csv"), start, end)
        else:
            raise NotImplementedError(f"price_source={price_source} 未实现")
        # 真实月度日历；按 universe 顺序对齐列（缺列→NaN）
        rets = rets.reindex(columns=[c2t.get(c) for c in universe])
        cov = rets.notna().mean(axis=0).values                     # 每股覆盖率
        keep = [i for i, c in enumerate(cov) if c >= rc.get("min_coverage", 0.6)]
        R = rets.values[:, keep]
        dates = rets.index
        returns = R
        features, labels = _features_labels(R)
        # 按可获得性映射：第 m 月用"avail≤该月"的最近季图（trim 到 keep）
        A_final = A_final_full[np.ix_(keep, keep)]
        A_pit = []
        for d in dates:
            j = max([k for k in range(len(avail)) if avail[k] <= d], default=0)
            A_pit.append(Q[j][np.ix_(keep, keep)])
        universe = [universe[i] for i in keep]
        price_note = f"{price_source}（真实价格；保留覆盖率≥{rc.get('min_coverage',0.6)}的 {len(keep)} 只）"

    A = A_final
    onto = (A > np.quantile(A[A > 0], 0.9)).astype(float) if (A > 0).any() else np.zeros_like(A)
    panel = Panel(
        dates=np.array(dates), tickers=np.array([c2t.get(c, c) for c in universe]),
        returns=returns, features=features, labels=labels,
        holder_stock_pit=[], holder_stock_final=None, ontology=onto,
        A_pit=A_pit, A_final=A_final, cusip2ticker=c2t,
        meta=dict(real=True, tags=tags, n_stocks=len(universe),
                  price_source=price_source, price_note=price_note,
                  avail=[str(a.date()) for a in avail],
                  n_mapped=sum(1 for v in c2t.values() if v),
                  n_months=int(len(dates))),
    )
    with open(pkl, "wb") as f:
        pickle.dump(panel, f)
    print(f"[load_real_panel] 已缓存 Panel: {pkl}  (N={len(universe)}, 月数={len(dates)})")
    return panel
