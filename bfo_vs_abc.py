"""
Bacterial Foraging Optimization (BFO)  vs  Artificial Bee Colony (ABC)
======================================================================
Comparative simulation on six standard benchmark functions.

Fairness rules used throughout
  * Both algorithms get exactly the same budget of objective-function
    evaluations (FEs): 2000 x D  (60,000 FEs at D = 30).
  * Every run is stopped by an FE counter, not by an iteration count, so the
    two algorithms cannot "buy" extra effort through cheaper iterations.
  * Both algorithms use 30 individuals and, for a given run number, start from
    the SAME random initial population (paired design).
  * The best-so-far error is logged at 100 equally spaced FE checkpoints.
  * Each algorithm has exactly one tuned parameter (BFO step size, ABC
    abandonment limit); they are tuned on pilot runs that use different
    random seeds from the main experiment.

Usage
  python bfo_vs_abc.py test               # ~1 min smoke test + timing
  python bfo_vs_abc.py tune  [--runs 10]  # pilot runs / sensitivity study
  python bfo_vs_abc.py main  [--runs 30]  # main experiment, D = 30
  python bfo_vs_abc.py scale [--runs 30]  # scalability, D = 10 and 50
  python bfo_vs_abc.py extra [--runs 30]  # supplementary: BFO with decaying step
  python bfo_vs_abc.py all                # tune -> main -> scale -> extra

Results are written to ./results/*.pkl and read by make_report.py.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import rankdata

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
N_CKPT = 100          # convergence checkpoints per run
TARGET = 1e-2         # "success" = best error <= TARGET
FE_PER_DIM = 2000     # budget = FE_PER_DIM * D
POP = 30              # BFO bacteria = ABC food sources (colony = 2 x 30 bees)


# --------------------------------------------------------------------------
# Benchmark functions (global minimum value 0 for every function)
# --------------------------------------------------------------------------
def f_sphere(z):
    return float(z @ z)


def f_rosenbrock(z):
    return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (z[:-1] - 1.0) ** 2))


def f_rastrigin(z):
    return float(10.0 * len(z) + np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z)))


def f_ackley(z):
    d = len(z)
    return float(-20.0 * np.exp(-0.2 * np.sqrt(np.sum(z * z) / d))
                 - np.exp(np.sum(np.cos(2.0 * np.pi * z)) / d) + 20.0 + np.e)


def f_griewank(z):
    i = np.arange(1, len(z) + 1)
    return float(np.sum(z * z) / 4000.0 - np.prod(np.cos(z / np.sqrt(i))) + 1.0)


def f_schwefel(z):
    return float(418.9828872724338 * len(z) - np.sum(z * np.sin(np.sqrt(np.abs(z)))))


# name -> (function, lower bound, upper bound, shifted?, type)
FUNC_SPECS = {
    "Sphere":     (f_sphere,     -100.0, 100.0, True,  "unimodal"),
    "Rosenbrock": (f_rosenbrock,  -30.0,  30.0, True,  "unimodal"),
    "Rastrigin":  (f_rastrigin,   -5.12,  5.12, True,  "multimodal"),
    "Ackley":     (f_ackley,      -32.0,  32.0, True,  "multimodal"),
    "Griewank":   (f_griewank,   -600.0, 600.0, True,  "multimodal"),
    "Schwefel":   (f_schwefel,   -500.0, 500.0, False, "multimodal"),
}
FUNC_ORDER = list(FUNC_SPECS)


class BudgetExhausted(Exception):
    pass


class Problem:
    """Objective wrapper: counts FEs, tracks best-so-far, logs convergence.

    The optimum of every function except Schwefel is moved away from the
    centre of the search space by a fixed random shift (identical for both
    algorithms) so that neither algorithm profits from a centre bias.
    """

    def __init__(self, name, D, budget):
        fn, lb, ub, shifted, _ = FUNC_SPECS[name]
        self.name, self.D, self.budget = name, D, budget
        self.fn, self.lb, self.ub = fn, lb, ub
        rs = np.random.default_rng(7919 * (FUNC_ORDER.index(name) + 1) + D)
        self.shift = rs.uniform(0.4 * lb, 0.4 * ub, D) if shifted else np.zeros(D)
        self.offset = 1.0 if name == "Rosenbrock" else 0.0  # Rosenbrock optimum is at z = 1
        self.step = budget // N_CKPT
        self.count = 0
        self.best = np.inf
        self.hist = np.full(N_CKPT, np.nan)
        self.hit_fe = None

    def __call__(self, x):
        if self.count >= self.budget:
            raise BudgetExhausted
        self.count += 1
        f = self.fn(x - self.shift + self.offset)
        if f < 0.0:                       # rounding noise around the optimum
            f = 0.0
        if f < self.best:
            self.best = f
            if self.hit_fe is None and f <= TARGET:
                self.hit_fe = self.count
        if self.count % self.step == 0:
            self.hist[self.count // self.step - 1] = self.best
        return f


# --------------------------------------------------------------------------
# Artificial Bee Colony (Karaboga, 2005)
# --------------------------------------------------------------------------
def abc(prob, rng, SN=POP, limit_factor=1.0, stats=None):
    """Employed bees -> onlooker bees (roulette wheel) -> scout bee.

    limit = limit_factor * SN * D   (Karaboga's recommended value is SN * D)
    """
    D, lb, ub = prob.D, prob.lb, prob.ub
    limit = max(1, int(round(limit_factor * SN * D)))
    X = rng.uniform(lb, ub, (SN, D))
    F = np.array([prob(x) for x in X])
    trial = np.zeros(SN, dtype=int)

    def neighbour_search(i, k, j, phi):
        v = X[i].copy()
        v[j] = min(max(X[i, j] + phi * (X[i, j] - X[k, j]), lb), ub)
        fv = prob(v)
        if fv < F[i]:                      # greedy selection
            X[i] = v
            F[i] = fv
            trial[i] = 0
        else:
            trial[i] += 1

    idx = np.arange(SN)
    while True:
        # employed bee phase
        ks = rng.integers(0, SN - 1, SN)
        ks += ks >= idx                    # partner k != i
        js = rng.integers(0, D, SN)
        phis = rng.uniform(-1.0, 1.0, SN)
        for i in range(SN):
            neighbour_search(i, ks[i], js[i], phis[i])

        # onlooker bee phase: fitter food sources get more visits
        fit = 1.0 / (1.0 + F)
        p = 0.9 * fit / fit.max() + 0.1
        p /= p.sum()
        sel = rng.choice(SN, size=SN, p=p)
        ks = rng.integers(0, SN - 1, SN)
        ks += ks >= sel
        js = rng.integers(0, D, SN)
        phis = rng.uniform(-1.0, 1.0, SN)
        for t in range(SN):
            neighbour_search(sel[t], ks[t], js[t], phis[t])

        # scout bee phase: abandon the most exhausted source if over the limit
        i = int(trial.argmax())
        if trial[i] > limit:
            if stats is not None:                  # optional counter used for diagnostics
                stats["scouts"] = stats.get("scouts", 0) + 1
            X[i] = rng.uniform(lb, ub, D)
            F[i] = prob(X[i])
            trial[i] = 0


# --------------------------------------------------------------------------
# Bacterial Foraging Optimization (Passino, 2002)
# --------------------------------------------------------------------------
def bfo(prob, rng, S=POP, Nc=50, Ns=4, Nre=4, Ped=0.25, c_frac=0.01, decay=False):
    """Chemotaxis (tumble + swim) -> reproduction -> elimination-dispersal.

    Step size C = c_frac * (ub - lb), constant, as in the original algorithm.
    Elimination-dispersal events repeat until the FE budget is spent.
    decay=True (supplementary variant only, not the canonical algorithm)
    shrinks C linearly with the fraction of the FE budget already used.
    The cell-to-cell signalling (swarming) term is omitted: with Passino's
    default coefficients exp(-0.2 * d^2) is numerically 0 for the distances
    that occur in these search spaces, so it has no effect.
    """
    D, lb, ub = prob.D, prob.lb, prob.ub
    C0 = c_frac * (ub - lb)
    C = C0
    P = rng.uniform(lb, ub, (S, D))
    J = np.array([prob(p) for p in P])
    half = S // 2
    while True:                                   # elimination-dispersal events
        for _ in range(Nre):                      # reproduction steps
            health = np.zeros(S)
            for _ in range(Nc):                   # chemotactic steps
                if decay:
                    C = C0 * max(1e-3, 1.0 - prob.count / prob.budget)
                dirs = rng.uniform(-1.0, 1.0, (S, D))
                dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                for i in range(S):
                    d = C * dirs[i]
                    jlast = J[i]
                    P[i] = np.clip(P[i] + d, lb, ub)      # tumble (always taken)
                    J[i] = prob(P[i])
                    m = 0
                    while m < Ns:                         # swim while improving
                        m += 1
                        if J[i] < jlast:
                            jlast = J[i]
                            P[i] = np.clip(P[i] + d, lb, ub)
                            J[i] = prob(P[i])
                        else:
                            break
                    health[i] += J[i]
            keep = np.argsort(health)[:half]          # healthiest half splits in two
            P = np.concatenate([P[keep], P[keep]])
            J = np.concatenate([J[keep], J[keep]])
        for i in range(S):                            # elimination-dispersal
            if rng.random() < Ped:
                P[i] = rng.uniform(lb, ub, D)
                J[i] = prob(P[i])


# --------------------------------------------------------------------------
# Experiment machinery
# --------------------------------------------------------------------------
def run_one(task):
    alg, fname, D, params, base_seed, run_id = task
    rng = np.random.default_rng(
        np.random.SeedSequence([base_seed, FUNC_ORDER.index(fname), D, run_id]))
    prob = Problem(fname, D, FE_PER_DIM * D)
    t0 = time.process_time()
    try:
        (abc if alg == "ABC" else bfo)(prob, rng, **params)
    except BudgetExhausted:
        pass
    cpu = time.process_time() - t0
    return dict(alg=alg, func=fname, D=D, run=run_id, params=params,
                final=prob.best, hit_fe=prob.hit_fe, cpu=cpu, fes=prob.count,
                hist=prob.hist.copy())


def run_tasks(tasks, procs, label):
    t0 = time.time()
    out = []
    with Pool(procs) as pool:
        for n, r in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            out.append(r)
            if n % 20 == 0 or n == len(tasks):
                print(f"[{label}] {n}/{len(tasks)} runs done, {time.time() - t0:.0f}s", flush=True)
    return out


def save(name, obj):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, name), "wb") as fh:
        pickle.dump(obj, fh)


def load(name):
    with open(os.path.join(RESULTS_DIR, name), "rb") as fh:
        return pickle.load(fh)


BFO_BASE = dict(S=POP, Nc=50, Ns=4, Nre=4, Ped=0.25)
BFO_C_GRID = [1e-4, 1e-3, 5e-3, 1e-2, 5e-2]
ABC_BASE = dict(SN=POP)
ABC_LIMIT_GRID = [0.1, 0.5, 1.0, 2.0]


def cmd_test(args):
    print("Smoke test: one run per algorithm and function, D=30, 6,000 FEs")
    global FE_PER_DIM
    FE_PER_DIM = 200
    for f in FUNC_ORDER:
        for alg, params in (("BFO", dict(BFO_BASE, c_frac=0.01)),
                            ("ABC", dict(ABC_BASE, limit_factor=1.0))):
            r = run_one((alg, f, 30, params, 1, 0))
            print(f"{f:11s} {alg}  FEs={r['fes']}  best={r['final']:.4g}  cpu={r['cpu']:.2f}s")


def cmd_tune(args):
    tasks = []
    for f in FUNC_ORDER:
        for run in range(args.runs):
            for c in BFO_C_GRID:
                tasks.append(("BFO", f, 30, dict(BFO_BASE, c_frac=c), 1000, run))
            for lf in ABC_LIMIT_GRID:
                tasks.append(("ABC", f, 30, dict(ABC_BASE, limit_factor=lf), 1000, run))
    res = run_tasks(tasks, args.procs, "tune")
    save("tune.pkl", res)

    best = {}
    for alg, key, grid in (("BFO", "c_frac", BFO_C_GRID), ("ABC", "limit_factor", ABC_LIMIT_GRID)):
        mean_err = np.array([[np.mean([r["final"] for r in res
                                       if r["alg"] == alg and r["func"] == f and r["params"][key] == v])
                              for v in grid] for f in FUNC_ORDER])           # (func, param)
        ranks = np.apply_along_axis(rankdata, 1, mean_err)
        avg_rank = ranks.mean(axis=0)
        best[key] = grid[int(np.argmin(avg_rank))]
        print(f"{alg} {key}: " + ", ".join(f"{v}->rank {a:.2f}" for v, a in zip(grid, avg_rank)))
    print("Selected:", best)
    with open(os.path.join(RESULTS_DIR, "best_params.json"), "w") as fh:
        json.dump(best, fh)


def tuned_params():
    with open(os.path.join(RESULTS_DIR, "best_params.json")) as fh:
        b = json.load(fh)
    return (dict(BFO_BASE, c_frac=b["c_frac"]), dict(ABC_BASE, limit_factor=b["limit_factor"]))


def cmd_main(args):
    bfo_p, abc_p = tuned_params()
    tasks = [(alg, f, 30, p, 2000, run)
             for f in FUNC_ORDER for run in range(args.runs)
             for alg, p in (("BFO", bfo_p), ("ABC", abc_p))]
    save("main.pkl", run_tasks(tasks, args.procs, "main"))


def cmd_extra(args):
    """Supplementary check: does a decaying step size close the gap?  (D = 30)"""
    grid = [0.01, 0.05, 0.1, 0.2]
    tasks = [("BFO", f, 30, dict(BFO_BASE, c_frac=c, decay=True), 1000, run)
             for f in FUNC_ORDER for run in range(10) for c in grid]
    pilot = run_tasks(tasks, args.procs, "extra-pilot")
    mean_err = np.array([[np.mean([r["final"] for r in pilot
                                   if r["func"] == f and r["params"]["c_frac"] == c])
                          for c in grid] for f in FUNC_ORDER])
    avg_rank = np.apply_along_axis(rankdata, 1, mean_err).mean(axis=0)
    c_best = grid[int(np.argmin(avg_rank))]
    print("BFO-decay c_frac ranks:", dict(zip(grid, np.round(avg_rank, 2))), "-> selected", c_best)
    p = dict(BFO_BASE, c_frac=c_best, decay=True)
    tasks = [("BFO", f, 30, p, 2000, run) for f in FUNC_ORDER for run in range(args.runs)]
    save("extra.pkl", run_tasks(tasks, args.procs, "extra-main"))


def cmd_scale(args):
    bfo_p, abc_p = tuned_params()
    tasks = [(alg, f, D, p, 3000, run)
             for D in (10, 50) for f in FUNC_ORDER for run in range(args.runs)
             for alg, p in (("BFO", bfo_p), ("ABC", abc_p))]
    save("scale.pkl", run_tasks(tasks, args.procs, "scale"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "tune", "main", "scale", "extra", "all"])
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--procs", type=int, default=max(1, min(os.cpu_count() or 1, 8)),
                    help="worker processes (default: number of CPU cores, at most 8)")
    a = ap.parse_args()
    runs_default = {"tune": 10, "main": 30, "scale": 30, "extra": 30}
    if a.cmd == "all":
        for stage in ("tune", "main", "scale", "extra"):
            a.runs = a.runs or runs_default[stage]
            globals()["cmd_" + stage](a)
            a.runs = None
    else:
        a.runs = a.runs or runs_default.get(a.cmd)
        globals()["cmd_" + a.cmd](a)
