"""
Drawing helpers for the Foraging Arena: colours, anti-aliased sprites (bacteria, bees,
flowers) and the painted nutrient-dish / meadow backgrounds.

Everything is drawn with pygame primitives at 4x size and scaled down, so there are no
image files to ship and the sprites are smooth on any screen.
"""
import math
import random

import numpy as np
import pygame

# ---- UI colours (dark surface; the two series colours pass the dataviz palette validator)
UI_BG = (17, 19, 23)
PANEL = (25, 25, 25)
PANEL_EDGE = (48, 51, 57)
INK = (236, 239, 244)
INK2 = (164, 172, 184)
INK3 = (108, 116, 128)
GRID = (52, 55, 60)
BFO_COL = (76, 155, 245)      # #4c9bf5
ABC_COL = (244, 114, 48)      # #f47230
GOOD = (122, 236, 152)
BAD = (242, 112, 104)
SENSE = (200, 224, 255)
GOLD = (255, 214, 96)

PETRI_STOPS = [(0.00, (8, 18, 32)), (0.28, (15, 40, 66)), (0.58, (34, 84, 98)),
               (0.80, (112, 128, 84)), (1.00, (236, 196, 84))]
MEADOW_STOPS = [(0.00, (172, 202, 138)), (0.30, (190, 215, 140)), (0.60, (224, 226, 126)),
                (0.85, (255, 210, 92)), (1.00, (255, 176, 50))]

PETALS = [(255, 118, 170), (250, 250, 255), (182, 142, 255), (255, 152, 92), (112, 184, 255), (240, 92, 200)]
BEE_COLORS = {"employed": (252, 200, 40), "onlooker": (255, 150, 38), "scout": (206, 96, 222)}


def lerp(a, b, u):
    u = max(0.0, min(1.0, u))
    return tuple(int(a[i] + (b[i] - a[i]) * u) for i in range(3))


def gradient(stops, t):
    xs = [s[0] for s in stops]
    out = np.empty(t.shape + (3,))
    for c in range(3):
        out[..., c] = np.interp(t, xs, [s[1][c] for s in stops])
    return out.astype(np.uint8)


def supersample(size, draw, ss=4):
    """Draw at ss x size on a transparent surface, then scale down (cheap anti-aliasing)."""
    big = pygame.Surface((size[0] * ss, size[1] * ss), pygame.SRCALPHA)
    draw(big, ss)
    return pygame.transform.smoothscale(big, size)


# ---------------------------------------------------------------- bacteria
def make_rod(q):
    """Rod-shaped bacterium facing +x.  q = health 0..1 (grey-olive = poor, bright cyan = healthy)."""
    sick, mid, good = (150, 150, 128), (84, 168, 224), (112, 236, 255)
    col = lerp(sick, mid, q / 0.5) if q < 0.5 else lerp(mid, good, (q - 0.5) / 0.5)
    edge = tuple(int(c * 0.5) for c in col)
    dark = tuple(int(c * 0.7) for c in col)

    def draw(s, k):
        cx, cy = 15 * k, 8 * k
        h, R = 5.0 * k, 4.4 * k
        for c, r in ((edge, R + 0.9 * k), (col, R)):
            pygame.draw.rect(s, c, (cx - h, cy - r, 2 * h, 2 * r))
            pygame.draw.circle(s, c, (cx - h, cy), r)
            pygame.draw.circle(s, c, (cx + h, cy), r)
        pygame.draw.ellipse(s, dark, (cx - 4.2 * k, cy - 1.7 * k, 8.4 * k, 3.4 * k))
        hl = pygame.Surface(s.get_size(), pygame.SRCALPHA)
        pygame.draw.ellipse(hl, (255, 255, 255, 95), (cx - 6.2 * k, cy - 3.7 * k, 9.5 * k, 2.2 * k))
        s.blit(hl, (0, 0))

    return supersample((30, 16), draw)


# ---------------------------------------------------------------- bees
def make_bee(body_col, frame):
    """Top-view bee facing +x.  frame 0 = wings spread, frame 1 = wings folded back."""
    def draw(s, k):
        cx, cy = 24 * k, 24 * k
        phi = math.radians(78 if frame == 0 else 34)
        for sign in (-1, 1):                                   # wings (behind the body)
            Lw, Ww = 15 * k, 8 * k
            ws = pygame.Surface((int(2 * Lw), int(2 * Lw)), pygame.SRCALPHA)
            r = pygame.Rect(Lw, Lw - Ww / 2, Lw, Ww)
            pygame.draw.ellipse(ws, (238, 246, 255, 150), r)
            pygame.draw.ellipse(ws, (140, 170, 205, 215), r, max(1, int(0.7 * k)))
            dx, dy = -math.cos(phi), sign * math.sin(phi)
            ws = pygame.transform.rotate(ws, -math.degrees(math.atan2(dy, dx)))
            s.blit(ws, ws.get_rect(center=(cx - 1 * k, cy + sign * 2.5 * k)))
        ab = pygame.Surface(s.get_size(), pygame.SRCALPHA)     # abdomen with stripes
        pygame.draw.ellipse(ab, body_col + (255,), (cx - 12.5 * k, cy - 6 * k, 17 * k, 12 * k))
        st = pygame.Surface(s.get_size(), pygame.SRCALPHA)
        for x0 in (-9.2, -4.8):
            pygame.draw.rect(st, (36, 30, 26, 255), (cx + x0 * k, cy - 7 * k, 2.5 * k, 14 * k))
        st.blit(ab, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        pygame.draw.polygon(s, (36, 30, 26), [(cx - 12 * k, cy - 1.6 * k), (cx - 16 * k, cy), (cx - 12 * k, cy + 1.6 * k)])
        s.blit(ab, (0, 0))
        s.blit(st, (0, 0))
        pygame.draw.ellipse(s, lerp(body_col, (120, 80, 20), 0.35) + (255,), (cx + 0.5 * k, cy - 5 * k, 9.5 * k, 10 * k))
        pygame.draw.circle(s, (40, 34, 30), (cx + 11.5 * k, cy), 3.7 * k)
        for sign in (-1, 1):
            pygame.draw.line(s, (40, 34, 30), (cx + 13 * k, cy + sign * 1.6 * k), (cx + 17.5 * k, cy + sign * 4.2 * k), max(1, int(0.9 * k)))
        pygame.draw.circle(s, (255, 255, 255), (cx + 12.4 * k, cy - 1.6 * k), 0.8 * k)
        pygame.draw.circle(s, (255, 255, 255), (cx + 12.4 * k, cy + 1.6 * k), 0.8 * k)

    return supersample((48, 48), draw)


# ---------------------------------------------------------------- flowers
def make_flower(ci, state):
    """state 0 = fresh, 1 = tired, 2 = wilted (the source has stopped improving)."""
    col = PETALS[ci % len(PETALS)]
    if state == 1:
        col = lerp(col, (176, 160, 136), 0.55)
    if state == 2:
        col = lerp(col, (150, 128, 100), 0.85)
    edge = tuple(int(c * 0.62) for c in col)
    length = (12.0, 10.5, 8.0)[state]

    def draw(s, k):
        cx, cy = 20 * k, 20 * k
        for p in range(6):
            ang = p * 60 + (0 if state < 2 else 9 * (p % 2))
            pw = pygame.Surface((int(30 * k), int(30 * k)), pygame.SRCALPHA)
            rr = pygame.Rect(17.5 * k, 15 * k - 4.6 * k, length * k, 9.2 * k)
            pygame.draw.ellipse(pw, edge, rr)
            pygame.draw.ellipse(pw, col, rr.inflate(-1.6 * k, -1.6 * k))
            pw = pygame.transform.rotate(pw, ang)
            s.blit(pw, pw.get_rect(center=(cx, cy)))
        disc, ring = ((255, 208, 64), (196, 132, 22)) if state < 2 else ((126, 100, 62), (84, 64, 38))
        pygame.draw.circle(s, ring, (cx, cy), 4.6 * k)
        pygame.draw.circle(s, disc, (cx, cy), 3.6 * k)

    return supersample((40, 40), draw)


class Sprites:
    def __init__(self):
        self.rods = [make_rod(q / 9) for q in range(10)]
        self.bees = {(role, f): make_bee(c, f) for role, c in BEE_COLORS.items() for f in (0, 1)}
        self.flowers = {(c, s): make_flower(c, s) for c in range(len(PETALS)) for s in range(3)}


# ---------------------------------------------------------------- backgrounds
def draw_hive(surf, cx, cy, font):
    sh = pygame.Surface((110, 40), pygame.SRCALPHA)
    pygame.draw.ellipse(sh, (0, 0, 0, 70), sh.get_rect())
    surf.blit(sh, (cx - 55, cy + 22))
    for k in range(5):
        w = 66 - k * 11
        y = cy + 18 - k * 13
        pygame.draw.ellipse(surf, (222, 176, 84) if k % 2 == 0 else (206, 156, 66), (cx - w / 2, y - 11, w, 24))
        pygame.draw.ellipse(surf, (150, 108, 40), (cx - w / 2, y - 11, w, 24), 2)
    pygame.draw.ellipse(surf, (58, 34, 16), (cx - 9, cy + 12, 18, 14))
    t = font.render("HIVE", True, (110, 78, 30))
    surf.blit(t, t.get_rect(center=(cx, cy + 42)))


def paint_field(nutrient, kind, size, seed=1, font=None, hive=None):
    """Turn a 0..1 nutrient map into the background picture of a world."""
    stops = PETRI_STOPS if kind == "petri" else MEADOW_STOPS
    rgb = gradient(stops, nutrient)
    surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1)))
    surf = pygame.transform.smoothscale(surf, (size, size))
    arr = pygame.surfarray.array3d(surf).astype(np.float32)
    rng = np.random.default_rng(seed)
    arr += rng.normal(0, 2.4, arr.shape[:2])[..., None]
    ix, iy = np.mgrid[0:size, 0:size]
    r = np.hypot(ix - size / 2, iy - size / 2) / (size * 0.72)
    arr *= (1.0 - (0.32 if kind == "petri" else 0.12) * np.clip(r, 0, 1.2) ** 2)[..., None]
    surf = pygame.surfarray.make_surface(np.clip(arr, 0, 255).astype(np.uint8))

    rnd = random.Random(seed)
    dec = pygame.Surface((size, size), pygame.SRCALPHA)
    if kind == "petri":
        for _ in range(260):                                   # agar speckles
            x, y = rnd.uniform(0, size), rnd.uniform(0, size)
            pygame.draw.circle(dec, (170, 215, 235, rnd.randint(10, 28)), (x, y), rnd.uniform(0.8, 2.4))
        for _ in range(7):                                     # a few faint bubbles
            x, y = rnd.uniform(20, size - 20), rnd.uniform(20, size - 20)
            pygame.draw.circle(dec, (190, 225, 240, 26), (x, y), rnd.uniform(6, 13), 1)
    else:
        for _ in range(900):                                   # grass blades
            x, y = rnd.uniform(0, size), rnd.uniform(0, size)
            for b in range(3):
                pygame.draw.line(dec, (96, 140, 70, rnd.randint(40, 90)), (x + b * 2, y),
                                 (x + b * 2 + rnd.uniform(-2.5, 2.5), y - rnd.uniform(4, 9)), 1)
        for _ in range(46):                                    # tiny daisies
            x, y = rnd.uniform(8, size - 8), rnd.uniform(8, size - 8)
            pygame.draw.circle(dec, (255, 255, 255, 150), (x, y), 2.2)
            pygame.draw.circle(dec, (250, 200, 60, 190), (x, y), 0.9)
    surf.blit(dec, (0, 0))
    if kind == "meadow" and hive is not None:
        draw_hive(surf, hive[0], hive[1], font)
    return surf
