"""
路B 日频臂:下载 417-universe 的日频复权价 → 日收益矩阵,缓存。
日频是功效最大的 regime(T:164月→~3300日),相关性图变化快=泄漏向量最强。
"""
import os, pickle, glob, numpy as np, pandas as pd

CACHE = "sec13f_cache/daily_returns.pkl"

def load_daily():
    if os.path.exists(CACHE):
        d = pickle.load(open(CACHE, "rb"))
        print(f"[daily] 复用缓存: {CACHE}  R{d['R'].shape}  {len(d['tickers'])} 票")
        return d
    # universe tickers from cached monthly panel
    f = sorted(glob.glob("sec13f_cache/panel_*.pkl"), key=os.path.getmtime)[-1]
    tickers = [str(t) for t in pickle.load(open(f, "rb")).tickers]
    import yfinance as yf
    y2orig = {}
    for t in tickers:
        y = t.replace("/", "-").replace(".", "-"); y2orig.setdefault(y, t)
    yqs = list(y2orig.keys())
    print(f"[daily] 下载 {len(yqs)} 票日频 2013-2026 ...")
    df = yf.download(yqs, start="2013-01-01", end="2026-06-01", interval="1d",
                     auto_adjust=True, progress=False, threads=True)
    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df
    close = close.reindex(columns=yqs).rename(columns=y2orig)
    # 保留覆盖率≥90% 的票(daily survivorship 由覆盖率过滤,与月频一致口径)
    cov = close.notna().mean()
    keep = cov[cov >= 0.90].index.tolist()
    close = close[keep].sort_index().ffill(limit=5)
    rets = close.pct_change().iloc[1:]
    R = rets.to_numpy(dtype=float)
    R = np.where(np.isfinite(R) & (np.abs(R) < 0.5), R, np.nan)   # 清极端/inf(日收益>50%视为错误)
    out = dict(R=R, tickers=keep, dates=rets.index.to_numpy())
    pickle.dump(out, open(CACHE, "wb"))
    print(f"[daily] 写缓存: R{R.shape}  保留 {len(keep)} 票(覆盖≥90%)  NaN frac={np.isnan(R).mean():.3f}")
    return out

if __name__ == "__main__":
    load_daily()
