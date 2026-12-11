"""
Builds tables (results_summary.md, results_per_run.csv) and figures (figures/*.png)
from the pickles written by bfo_vs_abc.py.   Run:  python make_report.py
"""
import json
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.stats import mannwhitneyu

from bfo_vs_abc import (BFO_C_GRID, ABC_LIMIT_GRID, FE_PER_DIM, FUNC_ORDER,
                        FUNC_SPECS, N_CKPT, POP, TARGET, BudgetExhausted, Problem, abc)

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

# ---- design tokens (validated light-mode palette; two series = slots 1 and 2)
SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
COL = {"BFO": "#257de0", "ABC": "#f47230"}
FLOOR = 1e-16          # errors are floored here so they can be drawn on a log axis
ALGS = ["BFO", "ABC"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.dpi": 200,
})


def load(name):
    with open(os.path.join(RES, name), "rb") as fh:
        return pickle.load(fh)


main, scale, tune, extra = load("main.pkl"), load("scale.pkl"), load("tune.pkl"), load("extra.pkl")
best_params = json.load(open(os.path.join(RES, "best_params.json")))


def vals(res, alg, func, D=None, key="final"):
    return np.array([r[key] for r in res if r["alg"] == alg and r["func"] == func
                     and (D is None or r["D"] == D)])


def s(x):                      # compact scientific formatting
    return "0" if x == 0 else f"{x:.2e}"


def pfmt(p):
    return "<1e-10" if p < 1e-10 else f"{p:.1e}"


def style(ax, grid_x=False):
    ax.grid(axis="x", visible=grid_x)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(labelsize=8, length=3, color=AXIS)


def header(fig, title, subtitle):
    fig.text(0.012, 0.985, title, fontsize=12.5, fontweight="bold", va="top", color=INK)
    fig.text(0.012, 0.945, subtitle, fontsize=9, va="top", color=INK2)


def legend(fig, x=0.988, y=0.985):
    handles = [plt.Line2D([0], [0], color=COL[a], lw=2, marker="o", ms=7,
                          markeredgecolor=SURFACE, markeredgewidth=1.5, label=a) for a in ALGS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(x, y), frameon=False,
               ncol=2, fontsize=9, labelcolor=INK, handlelength=1.6)


def logfix(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_formatter(NullFormatter())


# ======================================================================
# Figure 1 - convergence
# ======================================================================
fes = np.arange(1, N_CKPT + 1) * (FE_PER_DIM * 30 // N_CKPT)
fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
for ax, f in zip(axes.flat, FUNC_ORDER):
    for alg in ALGS:
        H = np.maximum(np.array([r["hist"] for r in main if r["alg"] == alg and r["func"] == f]), FLOOR)
        med = np.median(H, 0)
        q1, q3 = np.percentile(H, [25, 75], axis=0)
        ax.fill_between(fes, q1, q3, color=COL[alg], alpha=0.18, linewidth=0)
        ax.plot(fes, med, color=COL[alg], lw=2)
        ax.plot(fes[-1], med[-1], "o", color=COL[alg], ms=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(fes[-1] * 1.03, med[-1], alg, color=INK, va="center", fontsize=8.5)
    ax.axhline(TARGET, color=INK2, lw=0.9, ls=(0, (4, 3)))
    logfix(ax)
    ax.set_xlim(0, fes[-1] * 1.17)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
    ax.set_title(f"{f}  ·  {FUNC_SPECS[f][4]}", loc="left", fontsize=10, color=INK)
    style(ax)
for ax in axes[1]:
    ax.set_xlabel("function evaluations")
for ax in axes[:, 0]:
    ax.set_ylabel("best error so far")
axes[0, 0].text(fes[1], TARGET * 1.6, "target 0.01", fontsize=7.5, color=INK2)
header(fig, "Convergence of BFO and ABC (D = 30, 30 runs each)",
       "Median best-so-far error with interquartile band, log scale. Dashed line = success target 0.01; errors floored at 1e-16.")
legend(fig)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(f"{FIG}/fig1_convergence.png")
plt.close(fig)

# ======================================================================
# Figure 2 - final error distributions
# ======================================================================
fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
for ax, f in zip(axes.flat, FUNC_ORDER):
    data = [np.maximum(vals(main, a, f), FLOOR) for a in ALGS]
    bp = ax.boxplot(data, positions=[1, 2], widths=0.5, patch_artist=True, manage_ticks=False,
                    showfliers=False, medianprops=dict(color=INK, lw=2),
                    whiskerprops=dict(color=INK2, lw=1), capprops=dict(color=INK2, lw=1))
    jit = np.random.default_rng(0)
    for patch, pos, d, a in zip(bp["boxes"], [1, 2], data, ALGS):
        patch.set_facecolor(COL[a])
        patch.set_alpha(0.28)
        patch.set_linewidth(0)
        # every individual run, so a collapsed box is still visible
        ax.scatter(pos + jit.uniform(-0.17, 0.17, len(d)), d, s=22, color=COL[a], alpha=0.9,
                   edgecolors=SURFACE, linewidths=0.6, zorder=3)
    logfix(ax)
    ax.set_xlim(0.4, 2.6)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(ALGS, color=INK)
    ax.set_title(f"{f}  ·  {FUNC_SPECS[f][4]}", loc="left", fontsize=10, color=INK)
    style(ax)
for ax in axes[:, 0]:
    ax.set_ylabel("final error")
header(fig, "Final error after 60,000 evaluations (D = 30, 30 runs each)",
       "Each dot is one run. Box = interquartile range, black bar = median, whiskers = 1.5 × IQR. Log scale; each panel has its own axis.")
legend(fig)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(f"{FIG}/fig2_final_error_boxplots.png")
plt.close(fig)

# ======================================================================
# Figure 3 - scalability
# ======================================================================
DIMS = [10, 30, 50]
all_scale = scale + [r for r in main]
fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
for ax, f in zip(axes.flat, FUNC_ORDER):
    for alg in ALGS:
        m = [np.mean(vals(all_scale, alg, f, D)) for D in DIMS]
        ax.plot(range(3), np.maximum(m, FLOOR), color=COL[alg], lw=2, marker="o", ms=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(2.12, max(m[-1], FLOOR), alg, color=INK, va="center", fontsize=8.5)
    logfix(ax)
    ax.set_xlim(-0.2, 2.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"D = {d}" for d in DIMS], color=INK)
    ax.set_title(f"{f}  ·  {FUNC_SPECS[f][4]}", loc="left", fontsize=10, color=INK)
    style(ax)
for ax in axes[:, 0]:
    ax.set_ylabel("mean final error")
header(fig, "Effect of problem dimension (30 runs per point)",
       "Mean final error, log scale. Budget grows with dimension: 2,000 × D evaluations (20k, 60k, 100k).")
legend(fig)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(f"{FIG}/fig3_scalability.png")
plt.close(fig)

# ======================================================================
# Figure 4 - parameter sensitivity (pilot runs, 10 per setting)
# ======================================================================
fig, axes = plt.subplots(2, 6, figsize=(14, 5.8))
rows = [("BFO", "c_frac", BFO_C_GRID, "step size C / range"),
        ("ABC", "limit_factor", ABC_LIMIT_GRID, "limit / (SN·D)")]
for ri, (alg, key, grid, xl) in enumerate(rows):
    for ci, f in enumerate(FUNC_ORDER):
        ax = axes[ri, ci]
        mean, lo, hi = [], [], []
        for v in grid:
            e = np.maximum(np.array([r["final"] for r in tune if r["alg"] == alg and r["func"] == f
                                     and r["params"][key] == v]), FLOOR)
            mean.append(e.mean()); lo.append(np.percentile(e, 25)); hi.append(np.percentile(e, 75))
        xs = np.arange(len(grid))
        ax.vlines(xs, lo, hi, color=COL[alg], lw=1.2, alpha=0.6)
        ax.plot(xs, mean, color=COL[alg], lw=2, marker="o", ms=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        logfix(ax)
        y_lo, y_hi = min(lo + mean), max(hi + mean)       # show at least 2 decades so that
        pad = max(0.2, (2.0 - np.log10(y_hi / y_lo)) / 2)  # small differences are not blown up
        ax.set_ylim(y_lo / 10 ** pad, y_hi * 10 ** pad)
        ax.set_xlim(-0.4, len(grid) - 0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:g}" for v in grid], color=INK, fontsize=7.5)
        for tl, v in zip(ax.get_xticklabels(), grid):
            if v == best_params[key]:
                tl.set_fontweight("bold")
        if ri == 0:
            ax.set_title(f, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(xl, fontsize=8)
        if ci == 0:
            ax.set_ylabel(f"{alg}: mean error")
        style(ax)
header(fig, "Sensitivity to the one tuned parameter of each algorithm (D = 30, 10 pilot runs per setting)",
       "Mean error (dot) and interquartile range (line), log scale. Bold tick = setting chosen for the main experiment. "
       "ABC is flat because its scout phase (the only thing 'limit' controls) almost never fires in 60,000 evaluations.")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(f"{FIG}/fig4_sensitivity.png")
plt.close(fig)

# ======================================================================
# Tables
# ======================================================================
md = []
md.append("# BFO vs ABC - simulation results\n")
md.append("## 1. Experimental setup\n")
md.append(f"- Budget: {FE_PER_DIM} x D function evaluations per run (60,000 at D = 30), identical for both algorithms.")
md.append("- Population: 30 bacteria (BFO) / 30 food sources = 60 bees (ABC); same random initial population per run number.")
md.append(f"- BFO (Passino 2002): Nc = 50, Ns = 4, Nre = 4, Ped = 0.25, step C = {best_params['c_frac']} x (ub - lb) (tuned).")
md.append(f"- ABC (Karaboga 2005): SN = 30, limit = {best_params['limit_factor']} x SN x D (tuned), roulette-wheel onlookers.")
md.append("- Tuning: 10 pilot runs per setting with seeds different from the main experiment; setting with the best mean rank across the six functions was kept.")
md.append("- Main experiment: 30 independent runs per algorithm and function at D = 30. Scalability: D = 10, 30, 50 with 30 runs each.")
md.append("- Success = best error <= 0.01. All functions have a global minimum of 0, so final error = best objective value found.\n")
md.append("| Function | Type | Search range | Optimum moved from centre? |")
md.append("|---|---|---|---|")
for f in FUNC_ORDER:
    _, lb, ub, shifted, typ = FUNC_SPECS[f]
    md.append(f"| {f} | {typ} | [{lb:g}, {ub:g}] | {'yes (random shift)' if shifted else 'no (optimum at 420.97 per dimension)'} |")

md.append("\n## 2. Main result, D = 30, 30 runs, final error\n")
md.append("| Function | Algorithm | Mean | Std | Best | Worst | p-value (rank-sum) | Better algorithm |")
md.append("|---|---|---|---|---|---|---|---|")
rows_csv = []
wins = 0
for f in FUNC_ORDER:
    b, a = vals(main, "BFO", f), vals(main, "ABC", f)
    p = mannwhitneyu(a, b, alternative="two-sided").pvalue
    better = "ABC" if (p < 0.05 and a.mean() < b.mean()) else ("BFO" if (p < 0.05 and b.mean() < a.mean()) else "no significant difference")
    wins += better == "ABC"
    for alg, x in (("BFO", b), ("ABC", a)):
        last = alg == "ABC"
        md.append(f"| {f if alg == 'BFO' else ''} | {alg} | {s(x.mean())} | {s(x.std(ddof=1))} | {s(x.min())} | {s(x.max())} | "
                  f"{pfmt(p) if last else ''} | {better if last else ''} |")
        rows_csv.append(dict(function=f, algorithm=alg, mean=x.mean(), std=x.std(ddof=1), best=x.min(), worst=x.max(), p_value=p))
md.append(f"\nTwo-sided Wilcoxon rank-sum (Mann-Whitney U) test at 5 %: ABC is significantly better on {wins} of 6 functions.")
pa = [np.mean(vals(main, "ABC", f)[:, None] < vals(main, "BFO", f)[None, :]) for f in FUNC_ORDER]
md.append("Probability that a random ABC run beats a random BFO run: " +
          ", ".join(f"{f} {p:.2f}" for f, p in zip(FUNC_ORDER, pa)) + ".")

md.append("\n## 3. Reliability, speed and cost, D = 30\n")
md.append("| Function | BFO success | ABC success | BFO mean FEs to target | ABC mean FEs to target | BFO CPU s/run | ABC CPU s/run |")
md.append("|---|---|---|---|---|---|---|")
for f in FUNC_ORDER:
    cells = []
    sr, fe = {}, {}
    for alg in ALGS:
        h = [r["hit_fe"] for r in main if r["alg"] == alg and r["func"] == f]
        ok = [x for x in h if x is not None]
        sr[alg] = f"{len(ok)}/{len(h)}"
        fe[alg] = f"{np.mean(ok):,.0f}" if ok else "-"
    cpu = {a: np.mean(vals(main, a, f, key="cpu")) for a in ALGS}
    md.append(f"| {f} | {sr['BFO']} | {sr['ABC']} | {fe['BFO']} | {fe['ABC']} | {cpu['BFO']:.2f} | {cpu['ABC']:.2f} |")
md.append("\nCPU time is Python/NumPy process time on the machine that ran the simulation; both algorithms perform the same number of evaluations, so it mostly reflects bookkeeping overhead.")

md.append("\n## 4. Scalability: mean (std) of final error, 30 runs\n")
md.append("| Function | Algorithm | D = 10 | D = 30 | D = 50 |")
md.append("|---|---|---|---|---|")
sig = {D: 0 for D in DIMS}
for f in FUNC_ORDER:
    for alg in ALGS:
        cells = [f"{s(vals(all_scale, alg, f, D).mean())} ({s(vals(all_scale, alg, f, D).std(ddof=1))})" for D in DIMS]
        md.append(f"| {f if alg == 'BFO' else ''} | {alg} | " + " | ".join(cells) + " |")
    for D in DIMS:
        a, b = vals(all_scale, "ABC", f, D), vals(all_scale, "BFO", f, D)
        sig[D] += (mannwhitneyu(a, b, alternative="two-sided").pvalue < 0.05) and a.mean() < b.mean()
md.append("\nFunctions (out of 6) on which ABC is significantly better (rank-sum, 5 %): " +
          ", ".join(f"D = {D}: {sig[D]}" for D in DIMS) + ".")

md.append("\n## 5. Parameter sensitivity (D = 30, 10 pilot runs per setting, mean final error)\n")
for alg, key, grid, label in (("BFO", "c_frac", BFO_C_GRID, "step size C / (ub - lb)"),
                              ("ABC", "limit_factor", ABC_LIMIT_GRID, "limit / (SN x D)")):
    md.append(f"**{alg}** - {label}\n")
    md.append("| Setting | " + " | ".join(FUNC_ORDER) + " |")
    md.append("|---|" + "---|" * len(FUNC_ORDER))
    for v in grid:
        cells = [s(np.mean([r["final"] for r in tune if r["alg"] == alg and r["func"] == f and r["params"][key] == v]))
                 for f in FUNC_ORDER]
        md.append(f"| {v:g}{' (selected)' if v == best_params[key] else ''} | " + " | ".join(cells) + " |")
    md.append("")

md.append("**ABC scout events** - mean number of scout (abandonment) events per 60,000-evaluation run, "
          "replayed on the same 10 pilot seeds.\n")
md.append("| limit / (SN x D) | " + " | ".join(FUNC_ORDER) + " |")
md.append("|---|" + "---|" * len(FUNC_ORDER))
for lf in ABC_LIMIT_GRID:
    cells = []
    for f in FUNC_ORDER:
        counts = []
        for run in range(10):
            rng = np.random.default_rng(np.random.SeedSequence([1000, FUNC_ORDER.index(f), 30, run]))
            prob, st = Problem(f, 30, FE_PER_DIM * 30), {}
            try:
                abc(prob, rng, SN=POP, limit_factor=lf, stats=st)
            except BudgetExhausted:
                pass
            counts.append(st.get("scouts", 0))
        cells.append(f"{np.mean(counts):.1f}")
    md.append(f"| {lf:g} | " + " | ".join(cells) + " |")
md.append("\nAt this budget the abandonment limit is almost never reached, so ABC's results are practically "
          "independent of it; the value 0.1 was kept only because it won the (near-tied) mean-rank comparison.\n")

md.append("## 6. Supplementary check: does a decaying BFO step close the gap? (D = 30, 30 runs)\n")
ex_c = extra[0]["params"]["c_frac"]
md.append(f"Variant (not canonical BFO): step shrinks linearly to zero over the budget, initial step {ex_c} x (ub - lb), chosen on pilot runs.\n")
md.append("| Function | BFO (fixed step) | BFO (decaying step) | ABC | p-value, decaying BFO vs ABC |")
md.append("|---|---|---|---|---|")
for f in FUNC_ORDER:
    e = np.array([r["final"] for r in extra if r["func"] == f])
    p = mannwhitneyu(vals(main, "ABC", f), e, alternative="two-sided").pvalue
    md.append(f"| {f} | {s(vals(main, 'BFO', f).mean())} | {s(e.mean())} | {s(vals(main, 'ABC', f).mean())} | {pfmt(p)} |")

md.append("\n## 7. Figures\n")
md.append("- figures/fig1_convergence.png - median convergence curves with IQR band")
md.append("- figures/fig2_final_error_boxplots.png - distribution of final errors")
md.append("- figures/fig3_scalability.png - D = 10, 30, 50")
md.append("- figures/fig4_sensitivity.png - sensitivity to step size (BFO) and limit (ABC)")
with open(os.path.join(BASE, "results_summary.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(md) + "\n")

# ---- per-run CSV (raw data for the report appendix)
rows = []
for exp, res in (("main", main), ("scale", scale), ("bfo_decay", extra)):
    for r in res:
        rows.append(dict(experiment=exp, algorithm="BFO-decay" if exp == "bfo_decay" else r["alg"],
                         function=r["func"], D=r["D"], run=r["run"], final_error=r["final"],
                         fes_to_target=r["hit_fe"], cpu_seconds=round(r["cpu"], 3)))
pd.DataFrame(rows).sort_values(["experiment", "function", "D", "algorithm", "run"]).to_csv(os.path.join(BASE, "results_per_run.csv"), index=False)
print("done; ABC significantly better on", wins, "of 6 functions at D = 30")
