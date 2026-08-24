"""
Submission-grade reconstruction of the 3 active paper figures (nature-figure standard).
Backend: Python/matplotlib (exclusive). Editable SVG text, Arial, restrained palette,
bold lowercase panel labels, direct labels over legends, generous spacing (no overlap).
Data: real experiment JSONs (unchanged sources). Outputs -> paper/figures/{name}.{svg,pdf,png}.
Color semantics: blue=honest/observed, red=spurious/apparent, grey=null floor, teal=secondary, gold=MDE.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

# ── MANDATORY: editable SVG text + publication rcParams ──
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 8.7, "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 7.7,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.7, "legend.frameon": False,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.3,
    "axes.titlesize": 7.6, "figure.dpi": 120,
})
C_HON  = "#0F4D92"   # blue  — honest / observed / multi-seed
C_SPUR = "#B64342"   # red   — spurious / apparent single-seed
C_NULL = "#767676"   # grey  — degree-preserved null floor
C_SEC  = "#42949E"   # teal  — secondary / observed-effect band
C_GOLD = "#BC8A2E"   # gold  — MDE marker
ZK = dict(color="#C2C2C2", lw=0.8, ls=(0, (4, 3)), zorder=0)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "paper", "figures"); os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(HERE, f)))

def panel(ax, lab, x=-0.16, y=1.04):
    ax.text(x, y, lab, transform=ax.transAxes, fontsize=10.4, fontweight="bold",
            ha="left", va="bottom")

def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight",
                    dpi=(600 if ext == "png" else None))
    plt.close(fig)
    print("saved", name)

# ============================================================= Fig 1 — confounds (3 panels)
tg_single = J("pilot_results.json")["per_baseline"]["rsr-tgc"]["delta_ic"]["point"]
tg5 = {c["model"]: c for c in J("verify_coholding.json")["cells"]}["rsr-tgc"]
sc1 = {r["model"]: r for r in J("scope_expansion.json")["rows"]}["rsr-1hop"]
vf1 = {c["model"]: c for c in J("verify_fixed.json")["cells"]}["rsr-1hop"]
spc = J("sparsity_probe.json")

fig, (cA, cB, cC) = plt.subplots(1, 3, figsize=(4.72, 1.52),
                                 gridspec_kw={"wspace": 0.54, "left": 0.085, "right": 0.99, "bottom": 0.235, "top": 0.85})

def seedluck(ax, single, single_err, five_m, five_sd, lab_single, lab_five, ylim):
    ax.axhline(0, **ZK)
    ax.annotate("", xy=(1, five_m), xytext=(0, single),
                arrowprops=dict(arrowstyle="-|>", color="#BBBBBB", lw=1.0, shrinkA=6, shrinkB=6))
    if single_err is None:
        ax.plot([0], [single], "o", color=C_SPUR, ms=6.5, zorder=3)
    else:
        ax.errorbar([0], [single], yerr=single_err, fmt="o", color=C_SPUR, ms=6.5, capsize=3, elinewidth=1.0, zorder=3)
    ax.errorbar([1], [five_m], yerr=five_sd, fmt="o", color=C_HON, ms=6.5, capsize=3, elinewidth=1.0, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["single\nseed", "5 seeds\n(mean±SD)"])
    ax.set_xlim(-0.45, 1.55); ax.set_ylim(*ylim)
    ax.set_ylabel(r"$\Delta$L2  (rank-IC)")
    # point-offset keeps a fixed gap from the marker regardless of data scaling
    ax.annotate(lab_single, xy=(0, single), xytext=(8, 0), textcoords="offset points",
                color=C_SPUR, fontsize=8.0, ha="left", va="center")
    return ax

# (a) co-holding RSR-attention: spurious +0.041 -> 5-seed ~0
seedluck(cA, tg_single, None, tg5["dL2a_mean"], tg5["dL2a_sd"],
         f"+{tg_single:.3f}", "", (-0.045, 0.060))
cA.annotate(f"{tg5['dL2a_mean']:+.3f}\n±{tg5['dL2a_sd']:.3f}", xy=(1, tg5["dL2a_mean"]),
            xytext=(8, 0), textcoords="offset points", color=C_HON, fontsize=8.0, ha="left", va="center")
cA.set_title("Co-holding · RSR-TGC", loc="center", pad=4)
panel(cA, "a")

# (b) correlation RSR-1hop: spurious +0.012 (p=.026) -> 5-seed +0.003
seedluck(cB, sc1["dL2a"], [[sc1["dL2a"] - sc1["dL2a_ci"][0]], [sc1["dL2a_ci"][1] - sc1["dL2a"]]],
         vf1["dL2a_mean"], vf1["dL2a_sd"], "", "", (-0.022, 0.034))
# single-seed label sits up-and-right of its point so it clears both the error-bar cap
# (to its left) and the 5-seed marker (to its right) in the narrowed panel
cB.annotate(f"+{sc1['dL2a']:.3f}\n($p$=.026)", xy=(0, sc1["dL2a"]), xytext=(6, 3),
            textcoords="offset points", color=C_SPUR, fontsize=8.0, ha="left", va="bottom")
cB.annotate(f"{vf1['dL2a_mean']:+.3f}\n±{vf1['dL2a_sd']:.3f}",
            xy=(1, vf1["dL2a_mean"]), xytext=(8, 0), textcoords="offset points",
            color=C_HON, fontsize=8.0, ha="left", va="center")
cB.set_ylabel("")   # all three panels measure the same ΔL2; label only the leftmost
cB.set_title("Correlation · RSR-1hop", loc="center", pad=4)
panel(cB, "b")

# (c) sparsity sweep: ΔL2 never exceeds null floor
ret = [r["density"] * 100 for r in spc]
dl = [r["dL2a"] for r in spc]
dl_lo = [r["dL2a"] - r["dL2a_ci"][0] for r in spc]
dl_hi = [r["dL2a_ci"][1] - r["dL2a"] for r in spc]
nch = [r["null_cihi"] for r in spc]
x = np.arange(len(spc))
cC.axhline(0, **ZK)
cC.fill_between(x, nch, 0.085, color=C_NULL, alpha=0.10, lw=0, zorder=0)
cC.plot(x, nch, "s--", color=C_NULL, ms=3.4, lw=1.0, zorder=2)
cC.errorbar(x, dl, yerr=[dl_lo, dl_hi], fmt="o-", color=C_HON, ms=4.2, lw=1.2, capsize=2.4, elinewidth=0.8, zorder=3)
cC.set_xticks(x); cC.set_xticklabels([f"{r:.0f}%" for r in ret])
cC.set_xlim(-0.4, len(spc) - 0.6); cC.set_ylim(-0.060, 0.090)
cC.set_xlabel("edges retained"); cC.set_ylabel("")
cC.text(len(spc) - 1.05, 0.072, "null floor\n(95% CI upper)", color=C_NULL, fontsize=7.6, ha="right", va="center")
cC.text(0.04, -0.045, r"observed $\Delta$L2", color=C_HON, fontsize=7.6, ha="left", va="bottom")
cC.set_title("Sparsity sweep", loc="center", pad=4)
panel(cC, "c")
save(fig, "fig_confounds")

# ============================================================= Fig 2 — detectability (2 panels)
sbj = J("sandbox_power.json"); fr = J("frontier.json")
fig, (pa, pb) = plt.subplots(1, 2, figsize=(4.72, 1.66),
                             gridspec_kw={"wspace": 0.33, "left": 0.09, "right": 0.985, "bottom": 0.20, "top": 0.87})

# (a) semi-synthetic power curve
eff = [r["dl2_mean"] for r in sbj["rows"]]; pw = [r["power_nondegenerate"] for r in sbj["rows"]]
pa.axvspan(0.0, 0.009, color=C_SEC, alpha=0.12, lw=0)
pa.axvspan(0.017, 0.029, color=C_NULL, alpha=0.14, lw=0)
pa.axhline(0.8, **ZK)
pa.plot(eff, pw, "o-", color=C_HON, ms=4.8, lw=1.5, zorder=3)
pa.set_xlim(-0.002, max(eff) * 1.05); pa.set_ylim(-0.04, 1.08)
pa.set_xlabel(r"injected $\Delta$L2  (rank-IC)"); pa.set_ylabel("detection power")
pa.text(0.0008, 1.0, "observed\neffects", color="#2E6E78", fontsize=8.4, ha="left", va="top")
pa.text(0.023, 0.55, "real-panel\nMDE band", color=C_NULL, fontsize=8.4, ha="center", va="center")
pa.text(0.041, 0.86, "power 0.8", color="#9A9A9A", fontsize=8.4, ha="right", va="bottom")
pa.set_title("Semi-synthetic power curve", loc="center", pad=4, fontsize=8.7)
panel(pa, "a", x=-0.14)

# (b) detectability frontier on real 13F (ridge + attention)
rr = fr["real_ridge"]; anc = fr["real_anchor"]
dens = [r["density"] for r in rr]; mde = [r["mde"] for r in rr]
obs = anc["observed_max_effect"]
pb.axhspan(0, obs, color=C_SEC, alpha=0.12, lw=0)
pb.plot(dens, mde, "o-", color=C_HON, ms=4.8, lw=1.5, zorder=3, label="ridge (real 13F)")
if os.path.exists(os.path.join(HERE, "exp_a_tgcw_frontier.json")):
    ea = J("exp_a_tgcw_frontier.json")["rows"]
    pb.plot([r["density"] for r in ea], [r["mde"] for r in ea], "s--", color=C_SPUR, ms=4.4, lw=1.4, zorder=3, label="attention (real 13F)")
pb.set_xscale("log"); pb.set_xlim(0.0065, 1.7); pb.set_ylim(0, 0.020)
pb.set_xticks([0.01, 0.1, 1]); pb.set_xticklabels(["0.01", "0.1", "1"])
pb.xaxis.set_minor_formatter(plt.NullFormatter())
pb.set_xlabel("graph density (log scale)"); pb.set_ylabel(r"MDE  ($\Delta$L2, rank-IC)")
pb.text(0.42, obs * 0.55, r"observed $\leq$%.3f" % obs, color="#2E6E78", fontsize=8.4, ha="center", va="center")
# Annotate the rightmost (complete-graph) column with a short vertical arrow onto the
# topmost marker, so the connector never crosses either data series.
ea_mde0 = J("exp_a_tgcw_frontier.json")["rows"][0]["mde"] if os.path.exists(
    os.path.join(HERE, "exp_a_tgcw_frontier.json")) else mde[0]
pb.annotate("complete 13F graph\n= least detectable", xy=(1.0, ea_mde0), xytext=(0.60, 0.0196),
            fontsize=8.4, color="#444444", ha="right", va="top",
            arrowprops=dict(arrowstyle="->", color="#AAAAAA", lw=0.7,
                            shrinkA=2, shrinkB=3))
pb.text(0.0135, 0.0005, "sparser $\\Rightarrow$ detectable\n(both detectors)", color=C_HON, fontsize=8.4, ha="left", va="bottom")
pb.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=7.7)
pb.set_title("Detectability frontier", loc="center", pad=4, fontsize=8.7)
panel(pb, "b", x=-0.14)
save(fig, "fig_detect")

# ============================================================= Fig 3 — daily flagship decomposition (forest)
e = J("exp_e_daily_coholding.json")
labels = ["Leakage:\nsnap $-$ null (DoD)", "Stability:\nnull $-$ PIT", "Total:\nsnap $-$ PIT"]
data = [e["dod_leakage"], e["stability"], e["dl2"]]      # bottom -> top
cols = [C_SPUR, C_SEC, C_HON]
sigs = ["$p$=0.20  (n.s.)", "$p$=0.016", "$p$<0.001"]
mde = e["dl2"]["mde"]
fig, ax = plt.subplots(figsize=(4.72, 1.22), gridspec_kw={"left": 0.225, "right": 0.985, "bottom": 0.235, "top": 0.955})
# Reference lines: zero (no effect) and gold MDE (detectability threshold).
ax.axvline(0, **ZK)
ax.axvline(mde, color=C_GOLD, lw=1.0, ls=(0, (2, 2)), zorder=1)
# Detectability-threshold label, high in the empty top band so it never meets a CI bar.
ax.text(mde - 0.00018, 2.54, "MDE 0.006", color="#8A6A1E", fontsize=9.2, ha="right", va="center")
ax.annotate("", xy=(mde + 0.0016, 2.54), xytext=(mde + 0.00025, 2.54),
            arrowprops=dict(arrowstyle="-|>", color=C_GOLD, lw=0.8, shrinkA=0, shrinkB=0))
ax.text(mde + 0.0019, 2.54, "detectable", color="#8A6A1E", fontsize=9.2, ha="left", va="center")
# "No effect" anchor on the zero line, high in the empty top band (mirrors the MDE
# label) so it labels the reference without crowding the Leakage CI or the x-axis.
ax.text(-0.00022, 2.54, "no effect", color="#8C8C8C", fontsize=9.2, ha="right", va="center")
for y, (d, col, sig) in enumerate(zip(data, cols, sigs)):
    m = d["mean"]; lo, hi = d["ci"]
    hero = (y == 2)
    ax.plot([lo, hi], [y, y], color=col, lw=(3.4 if hero else 3.0),
            solid_capstyle="round", zorder=2)
    ax.plot([m], [y], "o", color=col, ms=(8.0 if hero else 7.0),
            mec="white", mew=1.0, zorder=3)
    ax.annotate(f"{m:+.4f}   {sig}", (hi, y), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=9.0, color=col,
                fontweight=("bold" if hero else "normal"))
# Decomposition cue (the thesis): the headline gap is the sum of the two parts.
ax.text(-0.0054, 1.50, r"Total $=$ Stability $+$ Leakage", color="#555555",
        fontsize=9.2, ha="left", va="center", style="italic")
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(labels, fontsize=8.8, linespacing=0.95)
ax.tick_params(axis="x", labelsize=9.2)
ax.set_ylim(-0.58, 2.66); ax.set_xlim(-0.006, 0.017)
ax.set_xlabel(r"$\Delta$rank-IC   (daily co-holding, $K$=3,305 cross-sections)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "fig_flagship")

# ============================================================= Fig 1 — PIT/snapshot motivation (3 panels)
# Goal: anchor the figureless methods region (S3-S5). (a) concept strip: what L2 leakage IS
# (PIT vs snapshot edges + do(g=snap) toggle + dE snapshot-only edge); (b) filing-lag clock
# (PIT reconstruction is well-defined); (c) edge-set divergence (snapshot != PIT, source is real).
# Honest by construction: no dL2/performance axis -> cannot read as "leakage found".
m1 = J("fig1_motivation.json")
fig = plt.figure(figsize=(4.72, 1.62))
gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.54,
                      left=0.005, right=0.985, bottom=0.22, top=0.85)
pA = fig.add_subplot(gs[0]); pB = fig.add_subplot(gs[1]); pC = fig.add_subplot(gs[2])

# ---- (a) concept strip: PIT vs snapshot co-holding edges along the filing timeline ----
pA.set_xlim(0, 1); pA.set_ylim(0, 1); pA.axis("off")
# de-float: extend the panel-a box DOWN (top unchanged so the title stays aligned with b/c).
# All panel-a content is in 0-1 axes coords, so the schematic stretches to fill the taller box and
# fixed-pt text takes a smaller fraction -> visual mass aligns with b/c's plot bodies, clearances only grow.
_pa = pA.get_position(); pA.set_position([_pa.x0, 0.12, _pa.width, _pa.y1 - 0.12])
# 4-node co-holding motif (shared layout, two tracks)
base = {"i": (0.06, 0.50), "j": (0.20, 0.86), "k": (0.20, 0.14), "l": (0.34, 0.50)}
avail = [("i", "j"), ("i", "k"), ("k", "l")]   # edges public by month t
future = ("j", "l")                             # edge not yet filed at t (= dE)

def draw_graph(ax, cy, edges_solid, edge_future, future_style, future_col, future_lw=1.7):
    pos = {n: (x, cy + (y - 0.5) * 0.42) for n, (x, y) in base.items()}
    for a, b in edges_solid:
        ax.plot(*zip(pos[a], pos[b]), color=C_HON, lw=1.5, zorder=2, solid_capstyle="round")
    a, b = edge_future
    ax.plot(*zip(pos[a], pos[b]), color=future_col, lw=future_lw, ls=future_style, zorder=2, solid_capstyle="round")
    for n, (x, y) in pos.items():
        ax.plot(x, y, "o", ms=7.5, color="white", mec="#444444", mew=0.9, zorder=3)
    return pos

# top track = PIT (future edge dashed/grey = not yet public); bottom = snapshot (future edge solid/teal = dE)
draw_graph(pA, 0.74, avail, future, (0, (2.2, 1.8)), "#9AA0A6")
draw_graph(pA, 0.26, avail, future, "-", C_SEC, future_lw=2.1)  # thicker teal = redundant non-colour cue (deuteranopia/B&W)
# do(g=snap) toggle arrow between the two tracks
pA.annotate("", xy=(0.135, 0.41), xytext=(0.135, 0.585),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.3, shrinkA=1, shrinkB=1))
pA.text(0.435, 0.50, r"$\mathrm{do}(g{=}\mathrm{snap})$", fontsize=8.0, ha="center", va="center", rotation=90, color="#333333")
# the dE edge: dashed/grey on PIT (not yet public), solid/teal on snapshot
pA.text(0.275, 0.905, "not yet\nfiled", fontsize=7.6, color="#8A8F94", ha="left", va="center")
pA.text(0.295, 0.375, "$\\Delta E$", fontsize=8.2, color="#2E6E78", ha="center", va="center")
# graph names, clear of the motif (nodes end at x=0.34): word label at the house annotation tier (<= title)
# ABOVE, math identity (held one step up by the sub/superscript >=6pt floor) BELOW. Colour, not size,
# carries the PIT-vs-snapshot semantic so the panel title stays the largest text in the panel.
pA.text(0.50, 0.825, "PIT graph", fontsize=8.4, ha="left", va="center", color=C_HON)
pA.text(0.50, 0.655, "$E_t^{\\mathrm{PIT}}$", fontsize=8.9, ha="left", va="center", color=C_HON)
pA.text(0.50, 0.345, "snapshot graph", fontsize=8.4, ha="left", va="center", color="#2E6E78")
pA.text(0.50, 0.175, "$E_t^{\\mathrm{snap}}{=}E_T$", fontsize=8.9, ha="left", va="center", color="#2E6E78")
pA.set_title("Graph-snapshot leakage", loc="center", pad=3, fontsize=8.7)
panel(pA, "a", x=-0.10, y=1.04)

# ---- (b) filing-lag clock: PIT admissibility is well-defined ----
fl = m1["filing_lag"]; p50 = np.array(fl["lag_p50"])
xq = np.arange(len(p50))
# decompressed: drop the off-scale 2013Q2 inception outlier (86 d) so the stable 41-45 d band fills
# the panel instead of being squashed under it; the inception exclusion is methodology and now lives
# in the caption. House density: one finding label (centred, 2-line so it clears both edges) + the line.
pB.axhline(45, **ZK)
pB.plot(xq[1:], p50[1:], "-", color=C_HON, lw=1.4, zorder=2)
pB.plot(xq[1:], p50[1:], "o", color=C_HON, ms=2.6, zorder=3)
pB.set_xlim(-1.5, len(p50) + 0.5); pB.set_ylim(40, 51)
pB.set_xticks([1, 13, 25, 37, 49]); pB.set_xticklabels(["'13", "'16", "'19", "'22", "'25"])
pB.set_yticks([42, 45, 48])
pB.set_xlabel("filing quarter"); pB.set_ylabel("filing lag (days)")
pB.text(52.5, 45.3, "45-day statutory", color="#9A9A9A", fontsize=7.6, ha="right", va="bottom")
pB.text(24, 48.7, "stable 41–45 d\n(52 quarters)", color=C_HON, fontsize=7.6, ha="center", va="center")
pB.set_title("PIT is well-defined", loc="center", pad=3, fontsize=8.7)
panel(pB, "b", x=-0.26)

# ---- (c) edge-set divergence: snapshot != PIT, the leakage source is real ----
dv = m1["divergence"]; hor = np.array(dv["horizon_months"], float); jd = np.array(dv["jaccard_dist"], float)
keep = hor >= 1
hm = hor[keep] / 12.0; jv = jd[keep]                       # horizon in years
pC.fill_between(hm, 0, jv, color=C_SEC, alpha=0.12, lw=0, zorder=0)
pC.plot(hm, jv, "-", color=C_SEC, lw=1.6, zorder=3)
pC.set_xscale("log")
pC.set_xlim(hm.min() * 0.9, hm.max() * 1.15); pC.set_ylim(0, 0.78)
pC.set_xticks([0.25, 1, 4, 13]); pC.set_xticklabels(["1q", "1y", "4y", "13y"])
pC.get_xaxis().set_minor_formatter(plt.NullFormatter())
pC.set_yticks([0, 0.2, 0.4, 0.6]); pC.set_yticklabels(["0", "20%", "40%", "60%"])
pC.set_xlabel("look-back horizon (log)"); pC.set_ylabel("edge-set divergence\nfrom snapshot", labelpad=1)
# anchor the two endpoints used in the prose
pC.annotate("10%", xy=(0.25, 0.106), xytext=(0.27, 0.20), fontsize=7.6, color="#2E6E78", ha="left", va="bottom",
            arrowprops=dict(arrowstyle="->", color="#9AA0A6", lw=0.7))
pC.text(13, 0.70, "70%", fontsize=7.6, color="#2E6E78", ha="right", va="bottom")
pC.text(0.52, 0.555, "snapshot-only\nstructure\n(source)", color="#2E6E78", fontsize=7.6, ha="center", va="center", zorder=4)
pC.set_title("snapshot $\\neq$ PIT", loc="center", pad=3, fontsize=8.7)
panel(pC, "c", x=-0.30)
save(fig, "fig_pit_motivation")

print("\nAll 4 paper figures rebuilt to submission grade -> paper/figures/")
