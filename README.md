# GTF-Bench

**A Point-in-Time Audit of Graph-Snapshot Leakage in GNN Stock Selection**
Kun Zhang, Chunwei Xia — School of Computing, University of Leeds
*PRICAI 2026 (Springer LNAI, to appear)*

GNN stock-selection backtests routinely build their relation graph from a single
end-of-sample snapshot. If edges take effect before their disclosure date, the graph
can leak future information. GTF-Bench turns that snapshot-versus-point-in-time (PIT)
choice into a **single controlled variable** on a real SEC Form 13F co-holding graph
(417 stocks, 164 monthly cross-sections, Nov 2012–Jun 2026), and pairs it with a falsifiable
audit protocol: multi-seed replication, non-degenerate null floors, paired
difference-of-differences tests, sparsity sweeps, multiple-comparison control, and
power/TOST analysis.

**Headline result.** Naive snapshot-vs-PIT comparisons produce apparent leakage that
does not survive the controls (seed luck, graph invariance, label overlap). At daily
frequency the snapshot graph significantly beats the PIT graph (ΔL2 = +0.0079
rank-IC, p < 0.001), but a non-degenerate null splits the gap into a **significant
stability component** (+0.0051, p = .016) and a **non-significant leakage residual**
(+0.0027, p = .20; TOST-bounded within ±0.01).

## Quickstart

```bash
pip install -r requirements.txt
python run_pilot.py                 # synthetic smoke test (no downloads, ~minutes, CPU)
```

Real-data pipeline (all inputs are public; ~2.9 GB of SEC ZIPs):

```bash
export SEC_UA="your-name your-email@example.edu"   # SEC requires a contact User-Agent
bash download_13f.sh                                # 53 quarters of Form 13F (2013Q2–2026Q2)
pip install yfinance torch                          # prices fetched at runtime; RSR models
python run_pilot.py --source real --model rsr
```

Prices are fetched on the fly from Yahoo Finance via `yfinance` and are **not
redistributed** here. CUSIP→ticker mapping uses the free OpenFIGI API (optional key
in `config.yaml` raises the rate limit). Everything runs on CPU; total out-of-pocket
cost is ≈ $0.

## Reproducing the paper

Each experiment writes a JSON that the paper's numbers are drawn from verbatim; the
committed JSONs are the exact run artifacts behind the camera-ready. (Exception: the
long–short Sharpe pair quoted in the paper, -0.46 to +0.95, is a run-log figure from the
single-seed diagnostic and is not stored in any JSON; every other headline number is.)

| Paper section | Script | Result JSON |
|---|---|---|
| §5.1 data / PIT reconstruction | `sec13f.py`, `data.py`, `graph.py`, `download_13f.sh` | `g1_metadata.json`, `fig1_motivation.json` |
| §5.2 universe robustness | `exp_c_universe.py`, `p1p2_robustness.py` | `exp_c_universe.json`, `p1p2_robustness.json` |
| §4.3 go-rate calibration | `gorate_calibration.py` | `gorate_calibration.json` |
| §6.1–6.2 co-holding cells + confound A | `verify_coholding.py`, `verify_tgcw.py`, `sparsity_probe.py` | `verify_coholding.json`, `verify_tgcw.json`, `sparsity_probe.json` |
| §6.3 confound B (correlation) | `verify_fixed.py`, `scope_expansion.py` | `verify_fixed.json`, `scope_expansion.json` |
| §6.4 existence test | `verify_existence.py` | `verify_existence.json` |
| §6.5 power / MDE / TOST | `g1_power.py`, `pooled_tost.py` | `g1_power.json`, `pooled_tost.json` |
| §6.6(a) semi-synthetic + native positive control | `sandbox_power.py`, `sandbox_tgc.py`, `exp_d_native_positive.py` | `sandbox_power.json`, `sandbox_tgc.json`, `exp_d_native_positive.json` |
| §6.6(b) detectability frontier | `frontier.py`, `exp_a_tgcw_frontier.py` | `frontier.json`, `exp_a_tgcw_frontier.json` |
| §6.6(c) daily correlation arm (label-disjoint) | `daily_arm.py`, `daily_arm_nonoverlap.py`, `daily_data.py` | `daily_arm.json`, `daily_arm_nonoverlap.json` |
| §6.7 daily co-holding flagship + decomposition | `exp_e_daily_coholding.py` | `exp_e_daily_coholding.json` |
| Figures 1–4 | `fig_paper.py` | reads the JSONs above |

Core modules: `models.py` (ridge / RSR-1hop / RSR-TGC and the weight-reading
RSR-TGC-w variant), `leakage.py` (nulls, dyadic bootstrap), `stats.py`
(block bootstrap, TOST), `synth.py` (semi-synthetic generator with a leak-strength
dial), `decision.py` (GO / NO-GO / inconclusive rules).

## Data and licensing

- **Code**: MIT (see `LICENSE`).
- **SEC Form 13F structured datasets**: U.S. public-domain government data,
  downloaded directly from sec.gov by `download_13f.sh`.
- **Prices**: fetched at runtime from Yahoo Finance via `yfinance`; not stored in or
  redistributed by this repository.

## Citation

```bibtex
@inproceedings{zhang2026gtfbench,
  title     = {A Point-in-Time Audit of Graph-Snapshot Leakage in {GNN} Stock Selection},
  author    = {Zhang, Kun and Xia, Chunwei},
  booktitle = {Proceedings of the 23rd Pacific Rim International Conference on
               Artificial Intelligence (PRICAI 2026)},
  publisher = {Springer},
  year      = {2026},
  note      = {To appear}
}
```
