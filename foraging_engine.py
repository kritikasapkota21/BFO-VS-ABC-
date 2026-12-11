"""
Step-wise (animatable) engines for BFO and ABC
==============================================
These classes run EXACTLY the same algorithms as bfo() and abc() in
bfo_vs_abc.py - same random numbers drawn in the same order, same decisions -
but as generators that hand back ONE EVENT PER FUNCTION EVALUATION
(a bacterium tumbles, a bee inspects a flower, ...).  The Foraging Arena turns
these events into moving bacteria and bees.

verify_engine.py proves the claim: for the same seed, these engines and the
batch functions produce identical convergence histories.

Event dictionaries (every event has "type" and "eval"; eval=True means the
event used up one function evaluation of the budget):

  BFO   init       i, new, f                       bacterium i placed in the dish
        tumble     i, old, new, f, f_prev, better  random-direction step (always taken)
        swim       i, old, new, f, f_prev, better  continues in the same direction while improving
        reproduce  keep, health, rep               healthiest half splits, other half dies
        disperse   i, old, new, f                  bacterium i thrown to a random place

  ABC   init       i, new, f                       food source i found
        employed   i, k, j, t, old, cand, f_cand, f_old, accepted
        onlooker   i, k, j, t, old, cand, f_cand, f_old, accepted
        phase      name = "employed" | "onlooker" (+ p, sel) | "scout" (+ worst, trial, limit)
        scout      i, old, new, f                  exhausted source replaced by a random one
"""
import numpy as np

from bfo_vs_abc import BudgetExhausted


# --------------------------------------------------------------------------
# Vectorised benchmark landscapes (used only to paint the nutrient / nectar map;
# tested against the scalar functions in verify_engine.py)
# --------------------------------------------------------------------------
def _sphere(z):
    return np.sum(z * z, axis=-1)


def _rosenbrock(z):
    return np.sum(100.0 * (z[..., 1:] - z[..., :-1] ** 2) ** 2 + (z[..., :-1] - 1.0) ** 2, axis=-1)


def _rastrigin(z):
    return 10.0 * z.shape[-1] + np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z), axis=-1)


def _ackley(z):
    d = z.shape[-1]
    return (-20.0 * np.exp(-0.2 * np.sqrt(np.sum(z * z, axis=-1) / d))
            - np.exp(np.sum(np.cos(2.0 * np.pi * z), axis=-1) / d) + 20.0 + np.e)


def _griewank(z):
    i = np.arange(1, z.shape[-1] + 1)
    return np.sum(z * z, axis=-1) / 4000.0 - np.prod(np.cos(z / np.sqrt(i)), axis=-1) + 1.0


def _schwefel(z):
    return 418.9828872724338 * z.shape[-1] - np.sum(z * np.sin(np.sqrt(np.abs(z))), axis=-1)


VECTOR_FUNCS = {"Sphere": _sphere, "Rosenbrock": _rosenbrock, "Rastrigin": _rastrigin,
                "Ackley": _ackley, "Griewank": _griewank, "Schwefel": _schwefel}


def landscape_grid(prob, n=250):
    """Objective value on an n x n grid of a 2-D problem; Z[row = y index, col = x index]."""
    if prob.D != 2:
        raise ValueError("landscape_grid needs a 2-D problem")
    xs = np.linspace(prob.lb, prob.ub, n)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx, gy], axis=-1)
    return VECTOR_FUNCS[prob.name](pts - prob.shift + prob.offset)


def nutrient_field(Z, gamma=2.2):
    """Map objective values to 0..1 'food richness' (1 = best).  Rank based, so
    even flat landscapes such as Ackley give a readable picture."""
    rank = Z.ravel().argsort().argsort() / (Z.size - 1)
    return ((1.0 - rank) ** gamma).reshape(Z.shape)


# --------------------------------------------------------------------------
# Bacterial Foraging Optimization (Passino, 2002) - same logic as bfo()
# --------------------------------------------------------------------------
class BFOEngine:
    kind = "BFO"

    def __init__(self, prob, rng, S=30, Nc=50, Ns=4, Nre=4, Ped=0.25, c_frac=0.01):
        if S % 2:
            raise ValueError("population size S must be even (the healthiest half splits in two)")
        self.prob, self.rng = prob, rng
        self.S, self.Nc, self.Ns, self.Nre, self.Ped = S, Nc, Ns, Nre, Ped
        self.C = c_frac * (prob.ub - prob.lb)
        self.P = rng.uniform(prob.lb, prob.ub, (S, prob.D))   # same first random draw as bfo()
        self.J = np.full(S, np.nan)
        self.counts = dict(tumbles=0, swims=0, better=0, splits=0, dispersed=0)
        self.stage, self.chem, self.rep, self.ed = "init", 0, 0, 0
        self.finished = False
        self._gen = self._run()

    @property
    def status(self):
        if self.stage == "init":
            return "Placing the bacteria in the dish"
        if self.stage == "chemotaxis":
            return f"Chemotaxis step {self.chem}/{self.Nc}  -  reproduction round {self.rep}/{self.Nre}"
        if self.stage == "reproduction":
            return "Reproduction: healthiest half splits, weakest half dies"
        return "Elimination-dispersal: some bacteria are moved at random"

    def next_event(self):
        if self.finished:
            return None
        try:
            return next(self._gen)
        except StopIteration:
            self.finished = True
            return None

    def _run(self):
        prob, rng, S = self.prob, self.rng, self.S
        D, lb, ub, C = prob.D, prob.lb, prob.ub, self.C
        Nc, Ns, Nre, Ped = self.Nc, self.Ns, self.Nre, self.Ped
        P, J = self.P, np.full(S, np.nan)     # NaN = "not measured yet"
        self.J = J
        half = S // 2
        try:
            for i in range(S):
                J[i] = prob(P[i])
                yield dict(type="init", eval=True, i=i, new=P[i].copy(), f=float(J[i]))
            while True:                                   # elimination-dispersal events
                self.ed += 1
                for r in range(Nre):                      # reproduction steps
                    self.rep = r + 1
                    health = np.zeros(S)
                    for c in range(Nc):                   # chemotactic steps
                        self.stage, self.chem = "chemotaxis", c + 1
                        dirs = rng.uniform(-1.0, 1.0, (S, D))
                        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                        for i in range(S):
                            d = C * dirs[i]
                            jlast = J[i]
                            old = P[i].copy()
                            P[i] = np.clip(P[i] + d, lb, ub)              # tumble (always taken)
                            J[i] = prob(P[i])
                            self.counts["tumbles"] += 1
                            better = bool(J[i] < jlast)
                            self.counts["better"] += better
                            yield dict(type="tumble", eval=True, i=i, old=old, new=P[i].copy(),
                                       f=float(J[i]), f_prev=float(jlast), better=better)
                            m = 0
                            while m < Ns:                                 # swim while improving
                                m += 1
                                if J[i] < jlast:
                                    jlast = J[i]
                                    old = P[i].copy()
                                    P[i] = np.clip(P[i] + d, lb, ub)
                                    J[i] = prob(P[i])
                                    self.counts["swims"] += 1
                                    better = bool(J[i] < jlast)
                                    self.counts["better"] += better
                                    yield dict(type="swim", eval=True, i=i, old=old, new=P[i].copy(),
                                               f=float(J[i]), f_prev=float(jlast), better=better)
                                else:
                                    break
                            health[i] += J[i]
                    keep = np.argsort(health)[:half]          # healthiest half splits in two
                    P = np.concatenate([P[keep], P[keep]])
                    J = np.concatenate([J[keep], J[keep]])
                    self.P, self.J = P, J
                    self.stage = "reproduction"
                    self.counts["splits"] += 1
                    yield dict(type="reproduce", eval=False, keep=keep.copy(), health=health.copy(), rep=r + 1)
                self.stage = "dispersal"
                for i in range(S):                            # elimination-dispersal
                    if rng.random() < Ped:
                        old = P[i].copy()
                        P[i] = rng.uniform(lb, ub, D)
                        J[i] = prob(P[i])
                        self.counts["dispersed"] += 1
                        yield dict(type="disperse", eval=True, i=i, old=old, new=P[i].copy(), f=float(J[i]))
        except BudgetExhausted:
            return


# --------------------------------------------------------------------------
# Artificial Bee Colony (Karaboga, 2005) - same logic as abc()
# --------------------------------------------------------------------------
class ABCEngine:
    kind = "ABC"

    def __init__(self, prob, rng, SN=30, limit_factor=1.0):
        self.prob, self.rng, self.SN = prob, rng, SN
        self.limit = max(1, int(round(limit_factor * SN * prob.D)))
        self.X = rng.uniform(prob.lb, prob.ub, (SN, prob.D))   # same first random draw as abc()
        self.F = np.full(SN, np.nan)
        self.trial = np.zeros(SN, dtype=int)
        self.counts = dict(accepted=0, rejected=0, scouts=0)
        self.stage, self.cycle = "init", 0
        self.finished = False
        self._gen = self._run()

    @property
    def status(self):
        if self.stage == "init":
            return "Scouting the meadow: first flowers found"
        what = {"employed": "employed bees search next to their own flower",
                "onlooker": "onlookers pick flowers by nectar quality",
                "scout": "scout replaces a flower that stopped improving"}[self.stage]
        return f"Cycle {self.cycle}  -  {what}"

    def next_event(self):
        if self.finished:
            return None
        try:
            return next(self._gen)
        except StopIteration:
            self.finished = True
            return None

    def _search(self, kind, i, k, j, phi, t):
        """Neighbour search + greedy selection (identical to neighbour_search() in abc())."""
        prob, X, F, trial = self.prob, self.X, self.F, self.trial
        v = X[i].copy()
        v[j] = min(max(X[i, j] + phi * (X[i, j] - X[k, j]), prob.lb), prob.ub)
        old, f_old = X[i].copy(), float(F[i])
        fv = prob(v)
        accepted = bool(fv < F[i])
        if accepted:                       # greedy selection
            X[i] = v
            F[i] = fv
            trial[i] = 0
            self.counts["accepted"] += 1
        else:
            trial[i] += 1
            self.counts["rejected"] += 1
        yield dict(type=kind, eval=True, i=int(i), k=int(k), j=int(j), t=int(t), old=old, cand=v.copy(),
                   f_cand=float(fv), f_old=f_old, accepted=accepted)

    def _run(self):
        prob, rng, SN = self.prob, self.rng, self.SN
        D, lb, ub = prob.D, prob.lb, prob.ub
        X, F, trial, limit = self.X, self.F, self.trial, self.limit
        try:
            for i in range(SN):
                F[i] = prob(X[i])
                yield dict(type="init", eval=True, i=i, new=X[i].copy(), f=float(F[i]))
            idx = np.arange(SN)
            while True:
                self.cycle += 1
                # employed bee phase
                self.stage = "employed"
                yield dict(type="phase", eval=False, name="employed")
                ks = rng.integers(0, SN - 1, SN)
                ks += ks >= idx                    # partner k != i
                js = rng.integers(0, D, SN)
                phis = rng.uniform(-1.0, 1.0, SN)
                for i in range(SN):
                    yield from self._search("employed", i, ks[i], js[i], phis[i], i)

                # onlooker bee phase: fitter food sources get more visits
                fit = 1.0 / (1.0 + F)
                p = 0.9 * fit / fit.max() + 0.1
                p /= p.sum()
                sel = rng.choice(SN, size=SN, p=p)
                self.stage = "onlooker"
                yield dict(type="phase", eval=False, name="onlooker", p=p.copy(), sel=sel.copy())
                ks = rng.integers(0, SN - 1, SN)
                ks += ks >= sel
                js = rng.integers(0, D, SN)
                phis = rng.uniform(-1.0, 1.0, SN)
                for t in range(SN):
                    yield from self._search("onlooker", sel[t], ks[t], js[t], phis[t], t)

                # scout bee phase: abandon the most exhausted source if over the limit
                self.stage = "scout"
                i = int(trial.argmax())
                yield dict(type="phase", eval=False, name="scout", worst=i, trial=int(trial[i]), limit=limit)
                if trial[i] > limit:
                    old = X[i].copy()
                    X[i] = rng.uniform(lb, ub, D)
                    F[i] = prob(X[i])
                    trial[i] = 0
                    self.counts["scouts"] += 1
                    yield dict(type="scout", eval=True, i=i, old=old, new=X[i].copy(), f=float(F[i]))
        except BudgetExhausted:
            return


def make_engine(kind, prob, rng, **params):
    return (ABCEngine if kind == "ABC" else BFOEngine)(prob, rng, **params)
