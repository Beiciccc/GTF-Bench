"""
真实 SEC 13F 结构化数据集 loader（公开免费，2013Q2 起）。

数据源：SEC Form 13F Data Sets（季度 ZIP，含 TSV 表）
  落地页 https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
  文件名按"申报窗口"日期区间命名，如 01dec2025-28feb2026_form13f.zip。
表（已对齐真实 schema）：
  SUBMISSION.tsv : ACCESSION_NUMBER, FILING_DATE(=可获得日), SUBMISSIONTYPE(13F-HR / 13F-HR/A), CIK, PERIODOFREPORT(持仓截至日)
  COVERPAGE.tsv  : ACCESSION_NUMBER, ISAMENDMENT, AMENDMENTTYPE, CONFDENIEDEXPIRED, FILINGMANAGER_NAME, ...
  INFOTABLE.tsv  : ACCESSION_NUMBER, CUSIP, VALUE, SSHPRNAMT, SSHPRNAMTTYPE, PUTCALL, ...

注意（计划 §3 的口径要求）：
  - filing date 用 SUBMISSION.FILING_DATE（本数据集为日期粒度；如需 acceptanceDatetime 的精确时刻
    需另抓 EDGAR filing-index，此处日期足够估披露滞后与建 PIT 图）。
  - amendment：SUBMISSIONTYPE 含 '/A' 或 COVERPAGE.ISAMENDMENT='Y'；生产版按 acceptanceDatetime 取最新有效版、绝不回填。
  - 仅取非衍生普通持仓：PUTCALL 为空 且 SSHPRNAMTTYPE='SH'。
"""
from __future__ import annotations
import os, io, zipfile, urllib.request
from collections import Counter
import numpy as np
import pandas as pd

BASE = "https://www.sec.gov/files/structureddata/data/form-13f-data-sets/{tag}_form13f.zip"
LANDING = "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets"
# 按 SEC 要求带含联系方式的 User-Agent（请改成你的真实邮箱）
USER_AGENT = os.environ.get("SEC_UA", "GTF-Bench-research academic-contact@example.edu")


def _req(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                "Accept-Encoding": "gzip, deflate"})


def list_dataset_tags(timeout: int = 30) -> list[str]:
    """抓落地页，返回可用的数据集 tag（如 '01dec2025-28feb2026'），按时间逆序。"""
    import re
    with urllib.request.urlopen(_req(LANDING), timeout=timeout) as r:
        html = r.read().decode("utf-8", "replace")
    tags = re.findall(r"form-13f-data-sets/([0-9a-z\-]+)_form13f\.zip", html)
    seen, out = set(), []
    for t in tags:
        if t not in seen:
            seen.add(t); out.append(t)
    return out


def download_quarter(tag: str, cache_dir: str = "sec13f_cache", timeout: int = 300) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{tag}_form13f.zip")
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    url = BASE.format(tag=tag)
    with urllib.request.urlopen(_req(url), timeout=timeout) as r, open(path, "wb") as f:
        f.write(r.read())
    return path


def _member(z: zipfile.ZipFile, name: str) -> str:
    """解析表在 zip 内的真实成员名：兼容根目录(SUBMISSION.tsv)或子目录(xxx/SUBMISSION.tsv)。
    个别季度(如 01jun2025-31aug2025) SEC 把表打包进了子文件夹。"""
    names = z.namelist()
    if name in names:
        return name
    for n in names:
        if n.endswith("/" + name) or n.endswith("\\" + name):
            return n
    raise KeyError(f"zip 内未找到 {name}（成员: {names[:5]}...）")


def _read_tsv(z: zipfile.ZipFile, name: str, usecols=None, dtype=str) -> pd.DataFrame:
    with z.open(_member(z, name)) as f:
        return pd.read_csv(io.TextIOWrapper(f, "utf-8", errors="replace"),
                           sep="\t", usecols=usecols, dtype=dtype, low_memory=False)


def _parse_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.str.title(), format="%d-%b-%Y", errors="coerce")


def load_quarter(tag: str, cache_dir: str = "sec13f_cache", universe: set | None = None,
                 universe_topn: int | None = None, shares_only: bool = True) -> dict:
    """
    解析一季：返回 dict(submissions, coverpage, holdings, universe, meta)。
    holdings: DataFrame[cik, cusip]（去重的 holder×stock 持有关系，限定 universe）。
    universe: 若为 None 且给定 universe_topn，则取该季按持有机构数排名 top-N 的 CUSIP。
    """
    path = download_quarter(tag, cache_dir)
    z = zipfile.ZipFile(path)

    sub = _read_tsv(z, "SUBMISSION.tsv",
                    usecols=["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK", "PERIODOFREPORT"])
    sub["FILING_DATE"] = _parse_date(sub["FILING_DATE"])
    sub["PERIODOFREPORT"] = _parse_date(sub["PERIODOFREPORT"])
    sub["lag_days"] = (sub["FILING_DATE"] - sub["PERIODOFREPORT"]).dt.days
    acc2cik = dict(zip(sub["ACCESSION_NUMBER"], sub["CIK"]))

    try:
        cov = _read_tsv(z, "COVERPAGE.tsv",
                        usecols=["ACCESSION_NUMBER", "ISAMENDMENT", "AMENDMENTTYPE", "CONFDENIEDEXPIRED"])
    except Exception:
        cov = pd.DataFrame()

    # ---- INFOTABLE：分块解析，限内存 ----
    cols = ["ACCESSION_NUMBER", "CUSIP", "PUTCALL", "SSHPRNAMTTYPE"]
    # Pass A：若未给 universe，按"持有该 CUSIP 的行数"近似流行度，选 top-N
    if universe is None and universe_topn:
        cnt = Counter()
        with z.open(_member(z, "INFOTABLE.tsv")) as f:
            for chunk in pd.read_csv(io.TextIOWrapper(f, "utf-8", "replace"), sep="\t",
                                     usecols=cols, dtype=str, chunksize=500_000, low_memory=False):
                if shares_only:
                    chunk = chunk[(chunk["PUTCALL"].isna() | (chunk["PUTCALL"].str.strip() == "")) &
                                  (chunk["SSHPRNAMTTYPE"] == "SH")]
                cnt.update(chunk["CUSIP"].dropna().tolist())
        universe = {c for c, _ in cnt.most_common(universe_topn)}

    # Pass B：建 holder×stock 去重关系（限 universe）
    pairs = set()
    with z.open(_member(z, "INFOTABLE.tsv")) as f:
        for chunk in pd.read_csv(io.TextIOWrapper(f, "utf-8", "replace"), sep="\t",
                                 usecols=cols, dtype=str, chunksize=500_000, low_memory=False):
            if shares_only:
                chunk = chunk[(chunk["PUTCALL"].isna() | (chunk["PUTCALL"].str.strip() == "")) &
                              (chunk["SSHPRNAMTTYPE"] == "SH")]
            if universe is not None:
                chunk = chunk[chunk["CUSIP"].isin(universe)]
            chunk = chunk.dropna(subset=["CUSIP"])
            chunk["cik"] = chunk["ACCESSION_NUMBER"].map(acc2cik)
            chunk = chunk.dropna(subset=["cik"])
            pairs.update(zip(chunk["cik"].tolist(), chunk["CUSIP"].tolist()))
    holdings = pd.DataFrame(list(pairs), columns=["cik", "cusip"])

    is_amend = sub["SUBMISSIONTYPE"].str.contains("/A", na=False)
    meta = dict(
        tag=tag, n_submissions=len(sub), n_amendments=int(is_amend.sum()),
        amend_rate=float(is_amend.mean()) if len(sub) else 0.0,
        lag_p50=float(np.nanpercentile(sub["lag_days"], 50)),
        lag_p90=float(np.nanpercentile(sub["lag_days"], 90)),
        lag_max=float(np.nanmax(sub["lag_days"])),
        n_filers=int(holdings["cik"].nunique()), n_stocks=int(holdings["cusip"].nunique()),
    )
    return dict(submissions=sub, coverpage=cov, holdings=holdings, universe=universe, meta=meta)


def coholding_adj(holdings: pd.DataFrame, universe: list) -> np.ndarray:
    """holder×stock 关系 -> [N,N] 共持邻接（被同一批 CIK 持有的股票相连，权=共同持有人数）。"""
    idx = {c: i for i, c in enumerate(universe)}
    sub = holdings[holdings["cusip"].isin(idx)]
    ciks = {c: k for k, c in enumerate(sub["cik"].unique())}
    H, N = len(ciks), len(universe)
    S = np.zeros((H, N))
    for cik, cusip in zip(sub["cik"], sub["cusip"]):
        S[ciks[cik], idx[cusip]] = 1.0
    C = S.T @ S
    np.fill_diagonal(C, 0.0)
    return C
