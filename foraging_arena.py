"""
FORAGING ARENA - BFO (bacteria) vs ABC (bees)
=============================================
Two living worlds that run the REAL algorithms side by side on the same landscape,
the same starting positions and the same budget of function evaluations:

  LEFT   a nutrient dish.  Each bacterium is one candidate solution of BFO.  It tumbles
         in a random direction, keeps swimming while the food gets richer, the healthiest
         half divides, the weakest half dies, and a few are swept away at random.
  RIGHT  a meadow.  Each flower is one food source of ABC.  Employed bees try a small
         change next to their flower, onlookers choose flowers by nectar quality, and a
         scout replaces a flower that stopped improving.

The brighter the glow in the picture, the lower (better) the benchmark function value.
Below the arenas a live chart shows the best error found so far by each algorithm.

Run:   python foraging_arena.py                    # interactive window
       python foraging_arena.py --function Ackley  # other landscape
       python foraging_arena.py --headless --seconds 25 --record demo.mp4   # make a video

Keys   SPACE pause / resume       RIGHT or .  one evaluation at a time (when paused)
       UP / DOWN  speed           1-6  choose function (Sphere, Rosenbrock, Rastrigin,
       N  new round (new seed)         Ackley, Griewank, Schwefel)
       R  replay same seed        T  trails      O  show optimum      A  auto-rounds
       S  save screenshot         H  help        ESC / Q  quit
"""
import os
import sys

if "--headless" in sys.argv:                      # must be set before pygame starts
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import argparse
import json
import math
import random
import shutil
import subprocess
import time
from collections import deque

import numpy as np
import pygame
from pygame.math import Vector2 as V2

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from arena_art import (ABC_COL, BAD, BFO_COL, GOLD, GOOD, GRID, INK, INK2, INK3, PANEL, PANEL_EDGE,
                       SENSE, UI_BG, Sprites, paint_field)
from bfo_vs_abc import FUNC_ORDER, FUNC_SPECS, Problem
from foraging_engine import ABCEngine, BFOEngine, landscape_grid, nutrient_field

W, H = 1280, 780
ARENA = 500
LEFT = pygame.Rect(20, 100, ARENA, ARENA)
RIGHT = pygame.Rect(760, 100, ARENA, ARENA)
MID = pygame.Rect(532, 100, 216, ARENA)
CHART = pygame.Rect(20, 648, 1240, 124)
HIVE = V2(58, 440)
FLOOR = 1e-12
SPEEDS = [10, 25, 50, 100, 200, 400, 800, 1600, 3200]


# ======================================================================
# helpers
# ======================================================================
class Fonts:
    def __init__(self):
        names = "segoeui,helveticaneue,sfprodisplay,arial,helvetica,dejavusans,freesans"

        def mk(size, bold=False):
            return pygame.font.SysFont(names, size, bold=bold)
        self.title, self.h2, self.body, self.bold = mk(22, True), mk(15, True), mk(13), mk(13, True)
        self.small, self.big, self.num, self.tiny = mk(12), mk(26, True), mk(17, True), mk(11)
        self._cache = {}

    def render(self, font, text, color):
        key = (id(font), text, color)
        surf = self._cache.get(key)
        if surf is None:
            if len(self._cache) > 800:
                self._cache.clear()
            surf = self._cache[key] = font.render(text, True, color)
        return surf


def put(dst, fonts, font, text, color, pos, anchor="tl"):
    s = fonts.render(font, text, color)
    r = s.get_rect()
    setattr(r, {"tl": "topleft", "tr": "topright", "tc": "midtop", "ml": "midleft", "mr": "midright",
                "c": "center", "bl": "bottomleft", "br": "bottomright"}[anchor], pos)
    dst.blit(s, r)
    return r


def fmt_err(v):
    return "0" if v <= 0 else f"{v:.2e}"


def optimum_xy(prob):
    z_star = {"Rosenbrock": 1.0, "Schwefel": 420.9687462275036}.get(prob.name, 0.0)
    return prob.shift + z_star - prob.offset


def angle_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


# ======================================================================
# worlds
# ======================================================================
class World:
    def __init__(self, prob, engine, bg, sprites, fonts):
        self.prob, self.engine, self.bg, self.sprites, self.fonts = prob, engine, bg, sprites, fonts
        self.canvas = pygame.Surface((ARENA, ARENA))
        self.fx = pygame.Surface((ARENA, ARENA), pygame.SRCALPHA)
        self.rings = []                       # [x, y, age, life, colour, radius, width]
        self.t = 0.0
        self.opt = self.px(optimum_xy(prob))
        self.trails_on = True
        self.opt_on = True

    def px(self, p):
        s = ARENA / (self.prob.ub - self.prob.lb)
        return V2((float(p[0]) - self.prob.lb) * s, (float(p[1]) - self.prob.lb) * s)

    def ring(self, p, col, life=0.45, r1=15, w=2):
        if len(self.rings) > 260:
            del self.rings[:80]
        self.rings.append([p.x, p.y, 0.0, life, col, r1, w])

    def tick_rings(self, dt):
        for r in self.rings:
            r[2] += dt
        self.rings = [r for r in self.rings if r[2] < r[3]]

    def draw_rings(self):
        for x, y, age, life, col, r1, w in self.rings[-160:]:
            u = age / life
            pygame.draw.circle(self.fx, col + (int(210 * (1 - u)),), (x, y), 3 + u * r1, w)

    def draw_optimum(self):
        if not self.opt_on:
            return
        x, y = self.opt
        pulse = 1.0 + 0.12 * math.sin(self.t * 3)
        pygame.draw.circle(self.fx, (255, 255, 255, 230), (x, y), 10 * pulse, 2)
        pygame.draw.circle(self.fx, (255, 255, 255, 230), (x, y), 2.5)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(self.fx, (255, 255, 255, 200), (x + dx * 13, y + dy * 13), (x + dx * 18, y + dy * 18), 2)


# ---------------------------------------------------------------- bacteria
class Bacterium:
    TRAIL_LIFE = 1.3

    BASE = 1.3                                # drawing size of a healthy bacterium

    def __init__(self, p, angle, fade_delay=0.0, scale=BASE):
        self.pos, self.target = V2(p), V2(p)
        self.angle = self.want = angle
        self.mode, self.mode_t = "idle", 0.0
        self.trail = []
        self.phase = random.uniform(0, 6.28)
        self.scale, self.scale_target = scale, self.BASE
        self.alpha, self.alpha_target = 0.0, 255.0
        self.delay = fade_delay
        self.quality = 0.5
        self.q_target = 0.5
        self.dying = False
        self.last = V2(p)

    def clone(self):
        c = Bacterium(self.pos + V2(math.cos(self.angle + 1.57), math.sin(self.angle + 1.57)) * 6,
                      self.angle + random.uniform(-1.0, 1.0), scale=0.7)
        c.alpha = 255.0
        c.quality = self.quality
        return c

    def update(self, dt, now):
        if self.delay > 0:
            self.delay -= dt
            return
        d = self.target - self.pos
        dist = d.length()
        self.pos += d * (1 - math.exp(-dt * 11.0))
        if dist > 0.8 and self.mode != "idle":
            self.want = math.atan2(d.y, d.x)
        elif dist > 3 and self.mode == "idle":
            self.want = math.atan2(d.y, d.x)
        self.angle += angle_diff(self.want, self.angle) * (1 - math.exp(-dt * (24 if self.mode == "tumble" else 14)))
        self.phase += dt * {"swim": 34, "tumble": 21}.get(self.mode, 9)
        self.mode_t -= dt
        if self.mode_t <= 0 and self.mode in ("tumble", "swim"):
            self.mode = "idle"
        if (self.pos - self.last).length() > 2.2:
            self.trail.append((self.pos.x, self.pos.y, now))
            self.last = V2(self.pos)
        while self.trail and now - self.trail[0][2] > self.TRAIL_LIFE:
            self.trail.pop(0)
        self.quality += (self.q_target - self.quality) * (1 - math.exp(-dt * 6))
        self.scale += (self.scale_target - self.scale) * (1 - math.exp(-dt * 5))
        self.alpha += (self.alpha_target - self.alpha) * (1 - math.exp(-dt * (4 if self.dying else 7)))

    def draw_trail(self, fx, now):
        pts = self.trail
        for k in range(1, len(pts)):
            a = int(120 * (1 - (now - pts[k][2]) / self.TRAIL_LIFE) * min(1.0, self.alpha / 255))
            if a > 4:
                pygame.draw.line(fx, (140, 214, 255, a), pts[k - 1][:2], pts[k][:2], 2)

    def draw_flagella(self, surf):
        if self.alpha < 20:
            return
        ca, sa = math.cos(self.angle), math.sin(self.angle)
        ax, ay = self.pos.x - ca * 8.6 * self.scale, self.pos.y - sa * 8.6 * self.scale
        tumble = self.mode == "tumble"
        shade = int(min(255, 120 + self.alpha * 0.55))
        col = (min(255, shade - 25), shade, 255)
        for f in range(3):
            spread = (f - 1) * 0.95 + 0.45 * math.sin(self.phase * 0.7 + f) if tumble else (f - 1) * 0.1
            amp, length = (3.4, 14.0) if tumble else (2.0, 17.0)
            cs, sn = math.cos(spread), math.sin(spread)
            pts = []
            for s in range(9):
                u = s / 8
                lx, ly = -u * length * self.scale, amp * u * math.sin(self.phase - 5.5 * u + f * 2.1)
                rx, ry = lx * cs - ly * sn, lx * sn + ly * cs
                pts.append((ax + rx * ca - ry * sa, ay + rx * sa + ry * ca))
            pygame.draw.aalines(surf, col, False, pts)

    def draw_body(self, surf, sprites):
        if self.alpha < 8:
            return
        lvl = max(0, min(9, int(self.quality * 9.99)))
        img = pygame.transform.rotozoom(sprites.rods[lvl], -math.degrees(self.angle), self.scale)
        if self.alpha < 250:
            img.set_alpha(int(self.alpha))
        surf.blit(img, img.get_rect(center=(self.pos.x, self.pos.y)))


class PetriWorld(World):
    def __init__(self, *a):
        super().__init__(*a)
        self.bact = [Bacterium(self.px(self.engine.P[i]), random.uniform(0, 6.28), fade_delay=i * 0.02)
                     for i in range(self.engine.S)]
        self.dying = []

    def on_event(self, ev):
        t = ev["type"]
        if t == "init":
            self.ring(self.px(ev["new"]), SENSE, 0.6, 22)
        elif t in ("tumble", "swim"):
            b = self.bact[ev["i"]]
            new, old = self.px(ev["new"]), self.px(ev["old"])
            b.target = new
            if (new - old).length() > 0.2:
                b.want = math.atan2(new.y - old.y, new.x - old.x)
            b.mode, b.mode_t = t, (0.34 if t == "tumble" else 0.24)
            self.ring(new, GOOD if ev["better"] else BAD, 0.38, 13 if ev["better"] else 9, 2 if ev["better"] else 1)
        elif t == "reproduce":
            keep = set(int(k) for k in ev["keep"])
            for idx, b in enumerate(self.bact):
                if idx not in keep:
                    b.dying, b.alpha_target, b.scale_target, b.mode = True, 0.0, 0.7, "idle"
                    self.dying.append(b)
            survivors = [self.bact[int(k)] for k in ev["keep"]]
            clones = [b.clone() for b in survivors]
            for b in survivors:
                b.scale = 1.75
                self.ring(b.pos, GOLD, 0.8, 28, 2)
            self.bact = survivors + clones
        elif t == "disperse":
            b = self.bact[ev["i"]]
            self.ring(self.px(ev["old"]), SENSE, 0.7, 28, 2)
            b.pos = self.px(ev["new"])
            b.target, b.last = V2(b.pos), V2(b.pos)
            b.trail.clear()
            b.alpha, b.mode = 0.0, "idle"
            self.ring(b.pos, SENSE, 0.7, 24, 2)

    def update(self, dt):
        self.t += dt
        J = self.engine.J
        if np.isnan(J).any():
            q = np.full(len(J), 0.5)
        else:
            q = 1.0 - J.argsort().argsort() / max(1, len(J) - 1)
        for i, b in enumerate(self.bact):
            b.q_target = float(q[i])
            b.update(dt, self.t)
        for b in self.dying:
            b.update(dt, self.t)
        self.dying = [b for b in self.dying if b.alpha > 6]
        self.tick_rings(dt)

    def draw(self):
        c, fx = self.canvas, self.fx
        c.blit(self.bg, (0, 0))
        fx.fill((0, 0, 0, 0))
        allb = self.bact + self.dying
        if self.trails_on:
            for b in allb:
                b.draw_trail(fx, self.t)
        self.draw_rings()
        self.draw_optimum()
        c.blit(fx, (0, 0))
        for b in sorted(allb, key=lambda b: b.pos.y):
            b.draw_flagella(c)
            b.draw_body(c, self.sprites)


# ---------------------------------------------------------------- bees & flowers
class Flower:
    def __init__(self, i, p):
        self.i, self.pos, self.color = i, V2(p), i % 6
        self.bloom, self.quality, self.wilt = 0.0, 0.5, 0.0


class Bee:
    TRAIL_LIFE = 0.4

    def __init__(self, role, pos):
        self.role, self.pos = role, V2(pos)
        self.angle = random.uniform(0, 6.28)
        self.visit, self.visit_t = None, 0.0
        self.ph = random.uniform(0, 6.28)
        self.trail = []
        self.spot = V2(random.uniform(-1, 1), random.uniform(-1, 1)) * 38

    def go(self, target, dur):
        self.visit, self.visit_t = V2(target), dur

    def update(self, dt, now, home, dance=0.0):
        wob = V2(math.cos(now * 1.7 + self.ph) * 6, math.sin(now * 2.3 + self.ph * 1.3) * 4.5)
        if dance > 0:
            wob += V2(math.sin(now * 17 + self.ph) * dance, math.cos(now * 9 + self.ph) * dance * 0.4)
        visiting = self.visit_t > 0
        tgt = self.visit if visiting else home + wob
        self.visit_t -= dt
        old = V2(self.pos)
        self.pos += (tgt - self.pos) * (1 - math.exp(-dt * (10 if visiting else 6)))
        v = self.pos - old
        if v.length() / max(dt, 1e-3) > 22:
            self.angle += angle_diff(math.atan2(v.y, v.x), self.angle) * (1 - math.exp(-dt * 16))
        if visiting and v.length() > 0.8:
            self.trail.append((self.pos.x, self.pos.y, now))
        while self.trail and now - self.trail[0][2] > self.TRAIL_LIFE:
            self.trail.pop(0)

    def draw_trail(self, fx, now):
        for k in range(1, len(self.trail)):
            a = int(100 * (1 - (now - self.trail[k][2]) / self.TRAIL_LIFE))
            if a > 6:
                pygame.draw.line(fx, (255, 240, 190, a), self.trail[k - 1][:2], self.trail[k][:2], 1)


class MeadowWorld(World):
    def __init__(self, *a):
        super().__init__(*a)
        eng = self.engine
        self.flowers = [Flower(i, self.px(eng.X[i])) for i in range(eng.SN)]
        self.employed = [Bee("employed", f.pos) for f in self.flowers]
        self.onlookers = [Bee("onlooker", HIVE + V2(random.uniform(-1, 1), random.uniform(-1, 1)) * 40)
                          for _ in range(eng.SN)]
        self.scout = Bee("scout", HIVE + V2(26, -32))
        self.ghosts = []                      # fading flowers [pos, colour, state, age, life, scale]
        self.p = None

    def on_event(self, ev):
        t = ev["type"]
        if t == "init":
            f = self.flowers[ev["i"]]
            f.bloom = 0.2
            self.ring(f.pos, SENSE, 0.6, 22)
        elif t in ("employed", "onlooker"):
            f = self.flowers[ev["i"]]
            cand = self.px(ev["cand"])
            bee = self.employed[ev["i"]] if t == "employed" else self.onlookers[ev["t"]]
            bee.go(cand, 0.15 if t == "employed" else 0.24)
            self.ring(cand, GOOD if ev["accepted"] else BAD, 0.38, 13 if ev["accepted"] else 9, 2 if ev["accepted"] else 1)
            if ev["accepted"]:
                self.ghosts.append([V2(f.pos), f.color, 0, 0.0, 0.5, 0.7 + 0.5 * f.quality])
                f.pos, f.bloom, f.wilt = cand, 0.15, 0.0
        elif t == "phase":
            self.p = ev["p"] if ev["name"] == "onlooker" else None
            if ev["name"] == "scout" and ev["trial"] > ev["limit"]:
                self.ring(self.flowers[ev["worst"]].pos, BAD, 0.9, 30, 3)
        elif t == "scout":
            f = self.flowers[ev["i"]]
            self.ghosts.append([V2(f.pos), f.color, 2, 0.0, 0.9, 0.8])
            f.pos, f.bloom, f.wilt = self.px(ev["new"]), 0.1, 0.0
            self.scout.go(f.pos, 1.1)
            self.ring(f.pos, (206, 96, 222), 1.0, 34, 3)

    def update(self, dt):
        self.t += dt
        eng = self.engine
        F = eng.F
        q = np.full(len(F), 0.5) if np.isnan(F).any() else 1.0 - F.argsort().argsort() / max(1, len(F) - 1)
        for i, f in enumerate(self.flowers):
            f.quality = float(q[i])
            f.bloom += (1.0 - f.bloom) * (1 - math.exp(-dt * 6))
            f.wilt = min(1.0, eng.trial[i] / max(1, eng.limit))
        for i, b in enumerate(self.employed):
            dance = 5.0 if self.p is not None and self.p[i] > 1.6 / eng.SN else 0.0
            b.update(dt, self.t, self.flowers[i].pos + b.spot * 0.4, dance)   # spread around the flower
        for b in self.onlookers:
            b.update(dt, self.t, HIVE + b.spot)
        self.scout.update(dt, self.t, HIVE + V2(26, -32))
        for g in self.ghosts:
            g[3] += dt
        self.ghosts = [g for g in self.ghosts if g[3] < g[4]]
        self.tick_rings(dt)

    def draw(self):
        c, fx = self.canvas, self.fx
        c.blit(self.bg, (0, 0))
        fx.fill((0, 0, 0, 0))
        bees = self.employed + self.onlookers + [self.scout]
        if self.trails_on:
            for b in bees:
                b.draw_trail(fx, self.t)
        if self.p is not None:                                  # waggle-dance halos: bigger = more popular
            pm = self.p.max()
            for f, p in zip(self.flowers, self.p):
                r = 12 + 34 * p / pm * (1 + 0.06 * math.sin(self.t * 6 + f.i))
                pygame.draw.circle(fx, GOLD + (36,), f.pos, r)
                pygame.draw.circle(fx, GOLD + (150,), f.pos, r, 2)
        for b in bees:                                          # shadows
            pygame.draw.ellipse(fx, (0, 0, 0, 55), (b.pos.x - 2, b.pos.y + 5, 15, 7))
        self.draw_rings()
        self.draw_optimum()
        c.blit(fx, (0, 0))
        for pos, col, state, age, life, sc in self.ghosts:
            img = pygame.transform.rotozoom(self.sprites.flowers[(col, state)], 0, sc * (1 - 0.4 * age / life))
            img.set_alpha(int(190 * (1 - age / life)))
            c.blit(img, img.get_rect(center=(pos.x, pos.y)))
        for f in sorted(self.flowers, key=lambda f: f.pos.y):
            state = 0 if f.wilt < 0.35 else 1 if f.wilt < 0.75 else 2
            img = pygame.transform.rotozoom(self.sprites.flowers[(f.color, state)], f.bloom * 20 - 20 * min(1, f.bloom),
                                            f.bloom * (0.78 + 0.5 * f.quality))
            c.blit(img, img.get_rect(center=(f.pos.x, f.pos.y)))
        frame = int(self.t * 38) % 2
        for b in sorted(bees, key=lambda b: b.pos.y):
            img = pygame.transform.rotozoom(self.sprites.bees[(b.role, (frame + int(b.ph)) % 2)], -math.degrees(b.angle), 0.8)
            c.blit(img, img.get_rect(center=(b.pos.x, b.pos.y - 5)))


# ======================================================================
# one round = one landscape, one seed, both algorithms
# ======================================================================
class Round:
    def __init__(self, app, fname, seed, counts):
        a = app.args
        self.fname, self.seed, self.counts = fname, seed, counts
        if counts:
            app.round_no += 1
        self.no = app.round_no
        self.budget = a.budget
        self.prob_b, self.prob_a = Problem(fname, 2, self.budget), Problem(fname, 2, self.budget)

        def rng():                          # identical seed -> identical starting populations
            return np.random.default_rng(np.random.SeedSequence([seed, FUNC_ORDER.index(fname), 2, 0]))
        random.seed(seed)
        self.bfo = BFOEngine(self.prob_b, rng(), c_frac=a.bfo_step, Nc=a.bfo_nc, Nre=a.bfo_nre)
        self.abc = ABCEngine(self.prob_a, rng(), limit_factor=a.abc_limit)
        bg_p, bg_m = app.backgrounds(fname)
        self.petri = PetriWorld(self.prob_b, self.bfo, bg_p, app.sprites, app.fonts)
        self.meadow = MeadowWorld(self.prob_a, self.abc, bg_m, app.sprites, app.fonts)
        self.hist_b, self.hist_a = [], []
        self.done, self.winner, self.done_t = False, None, 0.0

    def advance(self, n):
        for eng, world, hist, prob in ((self.bfo, self.petri, self.hist_b, self.prob_b),
                                       (self.abc, self.meadow, self.hist_a, self.prob_a)):
            used = 0
            while used < n and prob.count < prob.budget:
                ev = eng.next_event()
                if ev is None:
                    break
                world.on_event(ev)
                if ev["eval"]:
                    used += 1
                    hist.append(prob.best)
        if not self.done and self.prob_b.count >= self.budget and self.prob_a.count >= self.budget:
            self.done = True
            b, a = self.prob_b.best, self.prob_a.best
            self.winner = "draw" if (b == a or max(a, b) <= 1e-9) else ("ABC" if a < b else "BFO")


# ======================================================================
# application
# ======================================================================
class App:
    def __init__(self, args):
        self.args = args
        pygame.init()
        pygame.display.set_caption("Foraging Arena - BFO (bacteria) vs ABC (bees)")
        if args.headless:
            self.win = pygame.display.set_mode((W, H))
        else:
            dw, dh = pygame.display.get_desktop_sizes()[0]
            s = min(1.0, dw * 0.96 / W, dh * 0.88 / H)
            self.win = pygame.display.set_mode((int(W * s), int(H * s)), pygame.RESIZABLE)
        self.view = pygame.Surface((W, H))
        self.clock = pygame.time.Clock()
        self.fonts, self.sprites = Fonts(), Sprites()
        self.speed_i = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - args.speed))
        self.paused, self.step_pending = False, 0
        self.trails, self.opt, self.auto, self.help = True, True, args.auto, False
        self.seed, self.fname = args.seed, args.function
        self.wins = {"BFO": 0, "ABC": 0, "draw": 0}
        self.rounds_done, self.round_no, self.accum, self.running = 0, 0, 0.0, True
        self.field_cache, self.chart_lo, self.toast = {}, None, ("", 0.0)
        self.round = None
        self.new_round(count=True)

    # ---- setup
    def backgrounds(self, fname):
        if fname not in self.field_cache:
            prob = Problem(fname, 2, 1000)
            nut = nutrient_field(landscape_grid(prob, 250))
            self.field_cache[fname] = (
                paint_field(nut, "petri", ARENA, seed=1),
                paint_field(nut, "meadow", ARENA, seed=2, font=self.fonts.tiny, hive=(HIVE.x, HIVE.y)))
        return self.field_cache[fname]

    def new_round(self, count=True, fname=None, new_seed=False):
        if fname:
            self.fname = fname
        if new_seed:
            self.seed += 1
        self.round = Round(self, self.fname, self.seed, count)
        self.round.petri.trails_on = self.round.meadow.trails_on = self.trails
        self.round.petri.opt_on = self.round.meadow.opt_on = self.opt
        self.accum, self.chart_lo = 0.0, None

    def say(self, text):
        self.toast = (text, 2.2)

    # ---- input
    def handle(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.running = False
            elif e.type == pygame.KEYDOWN:
                k = e.key
                if k in (pygame.K_ESCAPE, pygame.K_q):
                    self.running = False
                elif k == pygame.K_SPACE:
                    self.paused = not self.paused
                elif k in (pygame.K_RIGHT, pygame.K_PERIOD):
                    self.paused, self.step_pending = True, self.step_pending + (10 if e.mod & pygame.KMOD_SHIFT else 1)
                elif k == pygame.K_UP:
                    self.speed_i = min(len(SPEEDS) - 1, self.speed_i + 1)
                elif k == pygame.K_DOWN:
                    self.speed_i = max(0, self.speed_i - 1)
                elif pygame.K_1 <= k <= pygame.K_6:
                    self.new_round(count=True, fname=FUNC_ORDER[k - pygame.K_1])
                elif k == pygame.K_n:
                    self.new_round(count=True, new_seed=True)
                elif k == pygame.K_r:
                    self.new_round(count=False)
                    self.say("Replaying the same seed (not counted in the score)")
                elif k == pygame.K_t:
                    self.trails = not self.trails
                    self.round.petri.trails_on = self.round.meadow.trails_on = self.trails
                elif k == pygame.K_o:
                    self.opt = not self.opt
                    self.round.petri.opt_on = self.round.meadow.opt_on = self.opt
                elif k == pygame.K_a:
                    self.auto = not self.auto
                    self.say("Auto-rounds ON" if self.auto else "Auto-rounds OFF")
                elif k == pygame.K_h:
                    self.help = not self.help
                elif k == pygame.K_s:
                    os.makedirs("screenshots", exist_ok=True)
                    path = os.path.join("screenshots", time.strftime("arena_%Y%m%d_%H%M%S.png"))
                    pygame.image.save(self.view, path)
                    self.say("Saved " + path)

    # ---- simulation step
    def update(self, dt):
        rd = self.round
        if not rd.done:
            if self.step_pending:
                n, self.step_pending = self.step_pending, 0
            elif self.paused:
                n = 0
            else:
                self.accum += SPEEDS[self.speed_i] * dt
                n, self.accum = int(self.accum), self.accum - int(self.accum)
            if n:
                rd.advance(n)
        else:
            rd.done_t += dt
            if rd.counts and not getattr(rd, "tallied", False):
                rd.tallied = True
                self.wins[rd.winner] += 1
                self.rounds_done += 1
                print(f"[round {self.rounds_done}] {rd.fname} seed {rd.seed}: BFO {rd.prob_b.best:.3e}  "
                      f"ABC {rd.prob_a.best:.3e}  ->  {rd.winner}", flush=True)
            if self.auto and rd.done_t > 2.2:
                self.new_round(count=True, new_seed=True)
                rd = self.round
        rd.petri.update(dt)
        rd.meadow.update(dt)
        if self.toast[1] > 0:
            self.toast = (self.toast[0], self.toast[1] - dt)

    # ---- drawing
    def draw(self):
        v, f, rd = self.view, self.fonts, self.round
        v.fill(UI_BG)
        spec = FUNC_SPECS[rd.fname]
        title = put(v, f, f.title, "Foraging Arena", INK, (20, 8))
        put(v, f, f.body, "BFO bacteria  vs  ABC bees", INK2, (title.right + 14, 14))
        put(v, f, f.small, f"2-D {rd.fname} ({spec[4]}). Same landscape, same starting positions, same budget of "
            f"{rd.budget:,} evaluations. Glow = better function value.", INK3, (20, 36))
        speed = "PAUSED" if self.paused else f"{SPEEDS[self.speed_i]:,} evaluations / s"
        put(v, f, f.bold, speed, GOLD if self.paused else INK, (W - 20, 10), "tr")
        put(v, f, f.small, "H = help   SPACE = pause   UP/DOWN = speed", INK3, (W - 20, 32), "tr")

        for rect, world, name, col, eng in ((LEFT, rd.petri, "BACTERIAL FORAGING (BFO)", BFO_COL, rd.bfo),
                                            (RIGHT, rd.meadow, "ARTIFICIAL BEE COLONY (ABC)", ABC_COL, rd.abc)):
            pygame.draw.rect(v, col, (rect.x, 58, 10, 10), border_radius=3)
            put(v, f, f.h2, name, INK, (rect.x + 18, 54))
            put(v, f, f.small, eng.status, INK2, (rect.x, 78))
            world.draw()
            v.blit(world.canvas, rect)
            corner = pygame.Surface((ARENA, ARENA), pygame.SRCALPHA)
            corner.fill(UI_BG + (255,))
            pygame.draw.rect(corner, (0, 0, 0, 0), corner.get_rect(), border_radius=16)
            v.blit(corner, rect)
            pygame.draw.rect(v, PANEL_EDGE, rect.inflate(2, 2), 2, border_radius=17)
        self.draw_stats()
        self.draw_middle()
        self.draw_chart()
        if rd.done:
            self.draw_result()
        if self.help:
            self.draw_help()
        if self.toast[1] > 0:
            put(v, f, f.bold, self.toast[0], INK, (W // 2, 616), "c")

    def draw_stats(self):
        v, f, rd = self.view, self.fonts, self.round
        c = rd.bfo.counts
        rows = ((LEFT, rd.prob_b, f"tumbles {c['tumbles']:,}   swim steps {c['swims']:,}   splits {c['splits']}   "
                 f"dispersed {c['dispersed']}"),
                (RIGHT, rd.prob_a, f"accepted {rd.abc.counts['accepted']:,}   rejected {rd.abc.counts['rejected']:,}   "
                 f"scouts {rd.abc.counts['scouts']}"))
        for rect, prob, line in rows:
            put(v, f, f.small, "best error", INK2, (rect.x, 608))
            put(v, f, f.num, fmt_err(prob.best), INK, (rect.x + 68, 604))
            put(v, f, f.small, f"evaluation {prob.count:,} / {prob.budget:,}", INK2, (rect.right, 608), "tr")
            put(v, f, f.small, line, INK3, (rect.x, 628))

    def draw_middle(self):
        v, f, rd = self.view, self.fonts, self.round
        r = MID
        x0, x1 = r.x + 8, r.right - 8
        put(v, f, f.small, f"ROUND {rd.no}" if rd.counts else "REPLAY (not scored)", INK3, (x0, r.y))
        put(v, f, f.big, rd.fname, INK, (x0, r.y + 16))
        put(v, f, f.small, f"{FUNC_SPECS[rd.fname][4]}  -  keys 1 to 6", INK3, (x0, r.y + 50))
        frac = min(1.0, rd.prob_b.count / rd.budget)
        put(v, f, f.small, "progress", INK2, (x0, r.y + 82))
        pygame.draw.rect(v, GRID, (x0, r.y + 100, x1 - x0, 8), border_radius=4)
        if frac > 0:
            pygame.draw.rect(v, INK2, (x0, r.y + 100, max(8, (x1 - x0) * frac), 8), border_radius=4)
        put(v, f, f.small, "best error so far", INK2, (x0, r.y + 124))
        for k, (name, col, prob) in enumerate((("BFO", BFO_COL, rd.prob_b), ("ABC", ABC_COL, rd.prob_a))):
            y = r.y + 146 + k * 28
            pygame.draw.circle(v, col, (x0 + 5, y + 9), 5)
            put(v, f, f.bold, name, INK, (x0 + 18, y))
            put(v, f, f.bold, fmt_err(prob.best), INK, (x1, y), "tr")
        b, a = rd.prob_b.best, rd.prob_a.best
        if rd.prob_b.count and rd.prob_a.count:
            gap = abs(math.log10(max(b, FLOOR)) - math.log10(max(a, FLOOR)))
            if gap < 0.05:
                put(v, f, f.bold, "level", INK, (x0, r.y + 202))
            else:
                who, col = ("ABC", ABC_COL) if a < b else ("BFO", BFO_COL)
                put(v, f, f.bold, f"{who} is ahead", INK, (x0, r.y + 198))
                put(v, f, f.tiny, f"by {gap:.1f} orders of magnitude", INK2, (x0, r.y + 216))
        put(v, f, f.small, "rounds won", INK2, (x0, r.y + 240))
        for k, (name, col) in enumerate((("BFO", BFO_COL), ("ABC", ABC_COL))):
            bx = x0 + k * 104
            pygame.draw.rect(v, PANEL, (bx, r.y + 258, 96, 50), border_radius=8)
            pygame.draw.rect(v, PANEL_EDGE, (bx, r.y + 258, 96, 50), 1, border_radius=8)
            pygame.draw.rect(v, col, (bx + 8, r.y + 270, 5, 26), border_radius=2)
            put(v, f, f.big, str(self.wins[name]), INK, (bx + 24, r.y + 264))
            put(v, f, f.tiny, name, INK3, (bx + 66, r.y + 288))
        # legend
        ly = r.y + 326
        put(v, f, f.small, "who is who", INK2, (x0, ly))
        sp = self.sprites
        items = [(sp.rods[8], "bacterium (blue-bright = healthy)", 1.0), (sp.flowers[(0, 0)], "flower = food source", 0.55),
                 (sp.bees[("employed", 0)], "employed bee", 0.5), (sp.bees[("onlooker", 0)], "onlooker bee", 0.5),
                 (sp.bees[("scout", 0)], "scout bee", 0.5)]
        for k, (img, label, sc) in enumerate(items):
            img = pygame.transform.rotozoom(img, 0, sc)
            cy = ly + 30 + k * 26
            v.blit(img, img.get_rect(center=(x0 + 14, cy)))
            put(v, f, f.tiny, label, INK2, (x0 + 36, cy), "ml")
        yy = ly + 30 + 5 * 26 + 2
        for col, label in ((GOOD, "green ring: step improved"), (BAD, "red ring: step was worse")):
            pygame.draw.circle(v, col, (x0 + 14, yy + 6), 5, 2)
            put(v, f, f.tiny, label, INK2, (x0 + 36, yy + 6), "ml")
            yy += 18

    def draw_chart(self):
        v, f, rd = self.view, self.fonts, self.round
        pygame.draw.rect(v, PANEL, CHART, border_radius=10)
        pygame.draw.rect(v, PANEL_EDGE, CHART, 1, border_radius=10)
        head = put(v, f, f.bold, "Best error found so far", INK, (CHART.x + 14, CHART.y + 7))
        put(v, f, f.tiny, "log scale, lower is better, x axis = function evaluations used", INK3, (head.right + 14, CHART.y + 9))
        plot = pygame.Rect(CHART.x + 66, CHART.y + 28, CHART.w - 66 - 62, CHART.h - 28 - 22)
        hb, ha = rd.hist_b, rd.hist_a
        if not hb or not ha:
            return
        hi = math.ceil(math.log10(max(hb[0], ha[0], 1e-3))) + 0.1
        low_now = min(min(hb), min(ha))
        target_lo = math.floor(math.log10(max(low_now, FLOOR))) - 0.6
        target_lo = min(target_lo, hi - 3)
        self.chart_lo = target_lo if self.chart_lo is None else self.chart_lo + (target_lo - self.chart_lo) * 0.15
        lo = self.chart_lo

        def X(e):
            return plot.x + plot.w * e / rd.budget

        def Y(val):
            u = (math.log10(max(val, FLOOR)) - lo) / (hi - lo)
            return plot.bottom - max(0.0, min(1.0, u)) * plot.h
        decades = list(range(math.ceil(lo), math.floor(hi) + 1))
        stride = 1 if len(decades) <= 6 else 2 if len(decades) <= 12 else 3
        for d in decades[::stride]:
            y = Y(10.0 ** d)
            pygame.draw.line(v, GRID, (plot.x, y), (plot.right, y), 1)
            put(v, f, f.tiny, f"1e{d}", INK3, (plot.x - 8, y), "mr")
        pygame.draw.line(v, PANEL_EDGE, (plot.x, plot.bottom), (plot.right, plot.bottom), 1)
        for e in (0, rd.budget // 2, rd.budget):
            put(v, f, f.tiny, f"{e:,}", INK3, (X(e), plot.bottom + 4), "tc")
        for hist, col, name in ((hb, BFO_COL, "BFO"), (ha, ABC_COL, "ABC")):
            stride = max(1, len(hist) // 700)
            pts = [(X(i + 1), Y(hist[i])) for i in range(0, len(hist), stride)] + [(X(len(hist)), Y(hist[-1]))]
            if len(pts) > 1:
                pygame.draw.lines(v, col, False, pts, 2)
            pygame.draw.circle(v, col, pts[-1], 5)
            pygame.draw.circle(v, PANEL, pts[-1], 5, 1)
        yb, ya = Y(hb[-1]), Y(ha[-1])
        if abs(yb - ya) < 14:
            mid = (yb + ya) / 2
            yb, ya = (mid - 7, mid + 7) if yb <= ya else (mid + 7, mid - 7)
        put(v, f, f.bold, "BFO", INK, (X(len(hb)) + 10, yb), "ml")
        put(v, f, f.bold, "ABC", INK, (X(len(ha)) + 10, ya), "ml")

    def draw_result(self):
        v, f, rd = self.view, self.fonts, self.round
        box = pygame.Rect(0, 0, 620, 158)
        box.center = (W // 2, 346)
        ov = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(ov, (16, 18, 22, 236), ov.get_rect(), border_radius=16)
        v.blit(ov, box)
        pygame.draw.rect(v, PANEL_EDGE, box, 2, border_radius=16)
        col = {"BFO": BFO_COL, "ABC": ABC_COL}.get(rd.winner, INK2)
        put(v, f, f.small, "ROUND COMPLETE", INK2, (box.centerx, box.y + 14), "tc")
        title = "Both reached the optimum (a tie)" if rd.winner == "draw" else f"{rd.winner} wins this round"
        put(v, f, f.big, title, col if rd.winner != "draw" else INK, (box.centerx, box.y + 36), "tc")
        put(v, f, f.body, f"final best error after {rd.budget:,} evaluations:   BFO {fmt_err(rd.prob_b.best)}    ABC {fmt_err(rd.prob_a.best)}",
            INK, (box.centerx, box.y + 78), "tc")
        put(v, f, f.small, f"score so far:  BFO {self.wins['BFO']}   -   ABC {self.wins['ABC']}", INK2, (box.centerx, box.y + 104), "tc")
        put(v, f, f.small, "N = new round with a new random seed     R = replay     1-6 = other function     A = auto-rounds",
            INK3, (box.centerx, box.y + 128), "tc")

    def draw_help(self):
        v, f = self.view, self.fonts
        box = pygame.Rect(0, 0, 700, 400)
        box.center = (W // 2, 340)
        ov = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(ov, (16, 18, 22, 246), ov.get_rect(), border_radius=16)
        v.blit(ov, box)
        pygame.draw.rect(v, PANEL_EDGE, box, 2, border_radius=16)
        put(v, f, f.h2, "How to read the arena", INK, (box.x + 24, box.y + 18))
        nc = self.args.bfo_nc
        lines = [("Left, BFO", "each bacterium tumbles to a random direction, then keeps swimming while it improves."),
                 ("", f"Every {nc} chemotactic steps the healthiest half splits and the weakest half dies."),
                 ("Right, ABC", "each flower is a food source. Employed bees test a small change next to their"),
                 ("", "own flower, onlookers prefer rich flowers (gold halo), scouts replace tired flowers."),
                 ("Rings", "green = the tested point is better, red = worse.  White cross = the true optimum.")]
        y = box.y + 56
        for a, b in lines:
            put(v, f, f.bold, a, GOLD, (box.x + 24, y))
            put(v, f, f.small, b, INK2, (box.x + 128, y + 1))
            y += 26
        y += 14
        pygame.draw.line(v, GRID, (box.x + 24, y - 8), (box.right - 24, y - 8), 1)
        keys = [("SPACE", "pause / resume", "RIGHT or .", "one evaluation (SHIFT = ten)"),
                ("UP / DOWN", "speed", "1 - 6", "choose the function"),
                ("N", "new round, new seed", "R", "replay the same seed (not scored)"),
                ("T", "trails on / off", "O", "optimum marker on / off"),
                ("A", "auto-rounds on / off", "S", "save a screenshot"),
                ("H", "close this help", "ESC / Q", "quit")]
        for a, b, c, d in keys:
            put(v, f, f.bold, a, GOLD, (box.x + 24, y))
            put(v, f, f.small, b, INK2, (box.x + 128, y + 1))
            put(v, f, f.bold, c, GOLD, (box.x + 366, y))
            put(v, f, f.small, d, INK2, (box.x + 466, y + 1))
            y += 28

    def present(self):
        ww, wh = self.win.get_size()
        if (ww, wh) == (W, H):
            self.win.blit(self.view, (0, 0))
        else:
            s = min(ww / W, wh / H)
            sw, sh = max(1, int(W * s)), max(1, int(H * s))
            self.win.fill(UI_BG)
            self.win.blit(pygame.transform.smoothscale(self.view, (sw, sh)), ((ww - sw) // 2, (wh - sh) // 2))
        pygame.display.flip()

    # ---- main loops
    def run(self):
        while self.running:
            dt = min(self.clock.tick(60) / 1000.0, 0.05)
            self.handle()
            self.update(dt)
            self.draw()
            self.present()
        pygame.quit()

    def run_headless(self):
        a, fps = self.args, 30
        dt = 1.0 / fps
        shots = sorted(float(x) for x in a.shots_at.split(",")) if a.shots_at else []
        if a.shots_dir:
            os.makedirs(a.shots_dir, exist_ok=True)
        ff = None
        gif_frames = []
        if a.record and a.record.lower().endswith(".mp4"):
            if not shutil.which("ffmpeg"):
                sys.exit("--record x.mp4 needs ffmpeg on the PATH (or use a .gif file name)")
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "veryfast", a.record],
                                  stdin=subprocess.PIPE)
        every = max(1, round(fps / a.gif_fps))
        total = int(a.seconds * fps)
        for n in range(total):
            self.update(dt)
            self.draw()
            now = (n + 1) * dt
            while shots and now >= shots[0]:
                path = os.path.join(a.shots_dir or ".", f"arena_{shots.pop(0):05.1f}s.png")
                pygame.image.save(self.view, path)
                print("saved", path, flush=True)
            if ff is not None:
                ff.stdin.write(pygame.image.tobytes(self.view, "RGB"))
            elif a.record and n % every == 0:
                gif_frames.append(self.grab_gif_frame(a.gif_width))
            if self.round.done and self.round.done_t > a.hold:
                break
        if ff is not None:
            ff.stdin.close()
            ff.wait()
            print("saved", a.record)
        elif gif_frames:
            gif_frames[0].save(a.record, save_all=True, append_images=gif_frames[1:], loop=0,
                               duration=int(1000 / a.gif_fps), optimize=False)
            print("saved", a.record)
        pygame.quit()

    def grab_gif_frame(self, width):
        from PIL import Image
        h = int(width * H / W)
        small = pygame.transform.smoothscale(self.view, (width, h))
        img = Image.frombytes("RGB", (width, h), pygame.image.tobytes(small, "RGB"))
        return img.quantize(colors=128, dither=Image.Dither.NONE)


def default_bfo_step():
    try:
        with open(os.path.join(HERE, "results", "best_params.json")) as fh:
            return float(json.load(fh)["c_frac"])
    except Exception:
        return 0.01


def main():
    ap = argparse.ArgumentParser(description="Foraging Arena: BFO bacteria vs ABC bees",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--function", default="Rastrigin", choices=FUNC_ORDER, help="benchmark landscape")
    ap.add_argument("--budget", type=int, default=4000, help="function evaluations per algorithm (2000 x D with D=2)")
    ap.add_argument("--seed", type=int, default=3, help="random seed (same start positions for both algorithms)")
    ap.add_argument("--speed", type=int, default=100, help="evaluations per second (change live with UP/DOWN)")
    ap.add_argument("--bfo-step", type=float, default=default_bfo_step(),
                    help="BFO step size as a fraction of the search range (value tuned in the experiment)")
    ap.add_argument("--bfo-nc", type=int, default=10,
                    help="BFO chemotactic steps per reproduction round (experiment: 50; 10 here so that splits "
                         "and dispersal also appear within the short 2-D budget)")
    ap.add_argument("--bfo-nre", type=int, default=4, help="BFO reproduction rounds per elimination-dispersal event")
    ap.add_argument("--abc-limit", type=float, default=0.3,
                    help="ABC abandonment limit as a multiple of SN x D (experiment: 0.1 at D = 30; 0.3 here so that "
                         "scout bees appear within the short 2-D budget)")
    ap.add_argument("--auto", action="store_true", help="start new rounds automatically and keep the score")
    ap.add_argument("--headless", action="store_true", help="no window: render frames/video/screenshots to files")
    ap.add_argument("--seconds", type=float, default=60, help="[headless] maximum simulated seconds")
    ap.add_argument("--hold", type=float, default=2.5, help="[headless] seconds to keep recording after the round ends")
    ap.add_argument("--record", help="[headless] write .mp4 (needs ffmpeg) or .gif")
    ap.add_argument("--gif-fps", type=int, default=10)
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--shots-at", help="[headless] comma separated seconds at which to save PNG screenshots")
    ap.add_argument("--shots-dir", help="[headless] folder for the screenshots")
    args = ap.parse_args()
    args.budget = max(200, args.budget)
    app = App(args)
    app.run_headless() if args.headless else app.run()


if __name__ == "__main__":
    main()
