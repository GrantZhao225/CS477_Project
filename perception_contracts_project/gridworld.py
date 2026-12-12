"""World model: true board, perceived (estimated) board, BFS controller, invariant,
simulated perception, and the feature library used by the contract learner.

Ground truth  gt  = (x, y)               true agent cell; the true obstacle set O is part of
                                         the board scenario and is NEVER shown to the agent.
Estimate      gte = (ex, ey, mask)       perceived agent cell + perceived obstacle map
                                         (bit c of mask = 1 means "cell c perceived blocked").

The controller plans a shortest path on the PERCEIVED board from the PERCEIVED cell and
executes the first step; the step is applied to the TRUE cell on the TRUE board.

Every function that the verifier reasons about exists twice: in Python (for sampling,
simulation and brute force) and in Z3 (for the teacher).  test_pcgrid.py checks that the
two versions agree.  Rows are y (0 at top): N = y-1, S = y+1, E = x+1, W = x-1.
"""
from dataclasses import dataclass
from functools import lru_cache
from collections import deque
import itertools, random
import z3

DIRS = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
DIR_NAMES = ["N", "S", "E", "W"]
MOVE_ORDER = ["E", "S", "W", "N"]          # controller tie-break order


@dataclass(frozen=True)
class Layout:
    n: int
    obstacles: frozenset
    goal: tuple
    start: tuple = (0, 0)
    name: str = "custom"

    @property
    def cells(self): return self.n * self.n
    def idx(self, x, y): return y * self.n + x
    def inb(self, x, y): return 0 <= x < self.n and 0 <= y < self.n

    def blocked(self, x, y):
        return (not self.inb(x, y)) or (x, y) in self.obstacles

    def free_cells(self):
        return [(x, y) for y in range(self.n) for x in range(self.n) if (x, y) not in self.obstacles]

    @property
    def true_mask(self):
        m = 0
        for (x, y) in self.obstacles: m |= 1 << self.idx(x, y)
        return m

    def z3_blocked(self, x, y):
        conds = [x < 0, x >= self.n, y < 0, y >= self.n]
        conds += [z3.And(x == ox, y == oy) for (ox, oy) in sorted(self.obstacles)]
        return z3.Or(*conds)


PRESETS = {
    "open":     [],
    "sparse":   [(2, 1), (1, 3)],
    "corridor": [(1, 1), (1, 2), (3, 2), (3, 3), (1, 4)],
    "dense":    [(1, 0), (3, 0), (1, 2), (2, 2), (3, 3), (0, 3), (2, 4)],
}


def make_layout(name, n=5):
    if name.startswith("random"):             
        parts = name[6:].split("_")
        return random_layout(n, int(parts[0]), int(parts[1]) if len(parts) > 1 else max(2, n * n // 5))
    obs = [(x, y) for (x, y) in PRESETS[name] if x < n and y < n]
    obs = frozenset(o for o in obs if o not in {(0, 0), (n - 1, n - 1)})
    L = Layout(n, obs, (n - 1, n - 1), (0, 0), name)
    assert reachable(L), name
    return L


def random_layout(n, seed, k):
    rng = random.Random(seed)
    cand = [(x, y) for x in range(n) for y in range(n) if (x, y) not in {(0, 0), (n - 1, n - 1)}]
    while True:
        L = Layout(n, frozenset(rng.sample(cand, k)), (n - 1, n - 1), (0, 0), f"random{seed}_{k}")
        if reachable(L): return L


def reachable(L):
    d = bfs_dist(L.n, L.goal, L.true_mask)
    return d[L.idx(*L.start)] < inf_of(L.n)


#planner
def inf_of(n): return n * n


def mask_blocked(n, mask, x, y):
    """Perceived blockedness; the agent knows the board size, so off-board = blocked."""
    return (not (0 <= x < n and 0 <= y < n)) or bool(mask >> (y * n + x) & 1)


@lru_cache(maxsize=200000)
def bfs_dist(n, goal, mask):
    """Distance-to-goal on the perceived board (INF = n*n for blocked/unreachable)."""
    INF = inf_of(n)
    d = [INF] * (n * n)
    gx, gy = goal
    if mask_blocked(n, mask, gx, gy): return tuple(d)
    d[gy * n + gx] = 0
    q = deque([(gx, gy)])
    while q:
        cx, cy = q.popleft()
        for (ddx, ddy) in DIRS.values():
            nx, ny = cx + ddx, cy + ddy
            if 0 <= nx < n and 0 <= ny < n and not mask_blocked(n, mask, nx, ny) and d[ny * n + nx] == INF:
                d[ny * n + nx] = d[cy * n + cx] + 1
                q.append((nx, ny))
    return tuple(d)


def controller(L, ex, ey, mask):
    """Acts ONLY on the estimate. Returns the move (dx, dy)."""
    n, INF = L.n, inf_of(L.n)
    if (ex, ey) == L.goal: return (0, 0)
    d = bfs_dist(n, L.goal, mask)
    de = d[ey * n + ex]
    best, bestv = (0, 0), INF
    for k in MOVE_ORDER:
        ddx, ddy = DIRS[k]
        nx, ny = ex + ddx, ey + ddy
        if 0 <= nx < n and 0 <= ny < n and not mask_blocked(n, mask, nx, ny):
            v = d[ny * n + nx]
            if v < bestv: best, bestv = (ddx, ddy), v
    return best if bestv < de else (0, 0)


def inv(L, x, y):
    """Safety invariant: the TRUE agent is on the board and not on a TRUE obstacle."""
    return not L.blocked(x, y)


def is_safe(L, row):
    """Does the controller, fed the estimate, keep the TRUE agent inside Inv?"""
    x, y, ex, ey, mask = row
    dx, dy = controller(L, ex, ey, mask)
    return inv(L, x + dx, y + dy)


class Z3Vars:
    """Symbolic (gt, gte): Ints x, y, ex, ey and one Bool per perceived cell."""
    def __init__(self, L, tag=""):
        self.L = L
        self.x, self.y = z3.Int("x" + tag), z3.Int("y" + tag)
        self.ex, self.ey = z3.Int("ex" + tag), z3.Int("ey" + tag)
        self.m = [z3.Bool(f"m{c}{tag}") for c in range(L.cells)]
        self.d = [z3.Int(f"d{c}{tag}") for c in range(L.cells)]   # BFS distances on perceived map

    def all_scalars(self): return [self.x, self.y, self.ex, self.ey]

    def m_at(self, px, py):
        """Perceived blockedness at a symbolic cell (off-board = blocked)."""
        n = self.L.n
        inside = z3.Or(*[z3.And(px == c % n, py == c // n, self.m[c]) for c in range(self.L.cells)])
        return z3.Or(px < 0, px >= n, py < 0, py >= n, inside)

    def d_at(self, px, py):
        n, INF = self.L.n, inf_of(self.L.n)
        e = z3.IntVal(INF)
        for c in reversed(range(self.L.cells)):
            e = z3.If(z3.And(px == c % n, py == c // n), self.d[c], e)
        return e

    def decode(self, model):
        ev = lambda t: model.eval(t, model_completion=True)
        mask = 0
        for c in range(self.L.cells):
            if z3.is_true(ev(self.m[c])): mask |= 1 << c
        return (ev(self.x).as_long(), ev(self.y).as_long(), ev(self.ex).as_long(), ev(self.ey).as_long(), mask)


def z3_bfs_constraints(L, v):
    """Bellman equations whose unique solution is the BFS distance map of the perceived board."""
    n, INF = L.n, inf_of(L.n)
    cons = []
    for c in range(L.cells):
        cx, cy = c % n, c // n
        if (cx, cy) == L.goal:
            cons.append(v.d[c] == z3.If(v.m[c], INF, 0))
            continue
        nb = [v.d[ny * n + nx] for (nx, ny) in ((cx + a, cy + b) for (a, b) in DIRS.values())
              if 0 <= nx < n and 0 <= ny < n]
        mn = nb[0]
        for t in nb[1:]: mn = z3.If(t < mn, t, mn)
        best = z3.If(mn + 1 < INF, mn + 1, INF)
        cons.append(v.d[c] == z3.If(v.m[c], INF, best))
    return cons


def z3_controller(L, v):
    """Same logic as controller(); returns (dx, dy) as Z3 Int terms."""
    INF = inf_of(L.n)
    cur, mx, my = z3.IntVal(INF), z3.IntVal(0), z3.IntVal(0)
    for k in MOVE_ORDER:
        ddx, ddy = DIRS[k]
        nx, ny = v.ex + ddx, v.ey + ddy
        val = z3.If(v.m_at(nx, ny), INF, v.d_at(nx, ny))
        better = val < cur
        cur = z3.If(better, val, cur)
        mx = z3.If(better, ddx, mx)
        my = z3.If(better, ddy, my)
    at_goal = z3.And(v.ex == L.goal[0], v.ey == L.goal[1])
    go = z3.And(z3.Not(at_goal), cur < v.d_at(v.ex, v.ey))
    return z3.If(go, mx, 0), z3.If(go, my, 0)


def z3_inv(L, x, y): return z3.Not(L.z3_blocked(x, y))


def z3_safe(L, v):
    dx, dy = z3_controller(L, v)
    return z3_inv(L, v.x + dx, v.y + dy)

R_DOMAIN = 2          # verification domain: |ex-x|, |ey-y| <= 2, ANY perceived map


def in_domain(L, row):
    x, y, ex, ey, _ = row
    return inv(L, x, y) and L.inb(ex, ey) and max(abs(ex - x), abs(ey - y)) <= R_DOMAIN


def z3_domain(L, v):
    n = L.n
    return [z3_inv(L, v.x, v.y), v.x >= 0, v.x < n, v.y >= 0, v.y < n,
            v.ex >= 0, v.ex < n, v.ey >= 0, v.ey < n,
            v.ex - v.x <= R_DOMAIN, v.x - v.ex <= R_DOMAIN,
            v.ey - v.y <= R_DOMAIN, v.y - v.ey <= R_DOMAIN]


def hamming_domain(L, K=2, R=R_DOMAIN):
    """Finite slice of the domain used for brute-force evaluation: perceived map within
    Hamming distance K of the true map, position error <= R.  (Verification covers ALL maps.)"""
    T = L.true_mask
    masks = [T]
    for k in range(1, K + 1):
        for cs in itertools.combinations(range(L.cells), k):
            m = T
            for c in cs: m ^= 1 << c
            masks.append(m)
    rows = []
    for (x, y) in L.free_cells():
        for ex in range(max(0, x - R), min(L.n, x + R + 1)):
            for ey in range(max(0, y - R), min(L.n, y + R + 1)):
                for m in masks:
                    rows.append((x, y, ex, ey, m))
    return rows


@dataclass(frozen=True)
class Noise:
    name: str
    R: int            # max Chebyshev position error of one frame
    p_pos: float      # prob. a frame mislocalises the agent
    p_miss: float     # prob. a true obstacle is perceived free in a frame
    p_false: float    # prob. a free cell is perceived blocked in a frame


NOISES = {
    "loc":   Noise("loc", 1, 0.40, 0.00, 0.00),     # localisation errors only
    "map":   Noise("map", 0, 0.00, 0.15, 0.03),     # obstacle-map errors only
    "mild":  Noise("mild", 1, 0.25, 0.08, 0.02),
    "heavy": Noise("heavy", 2, 0.45, 0.20, 0.05),
}


def sense(L, noise, rng, x, y):
    """One perception frame of the true state.  Only the returned estimate reaches the agent."""
    ex, ey = x, y
    if noise.R > 0 and rng.random() < noise.p_pos:
        offs = [(a, b) for a in range(-noise.R, noise.R + 1) for b in range(-noise.R, noise.R + 1) if (a, b) != (0, 0)]
        ox, oy = rng.choice(offs)
        ex, ey = min(max(x + ox, 0), L.n - 1), min(max(y + oy, 0), L.n - 1)   # clamped to the board
    mask = 0
    for c in range(L.cells):
        cx, cy = c % L.n, c // L.n
        t = (cx, cy) in L.obstacles
        b = (not t) if (rng.random() < (noise.p_miss if t else noise.p_false)) else t
        if b: mask |= 1 << c
    return (ex, ey, mask)


def sample_pair(L, noise, rng):
    x, y = rng.choice(L.free_cells())
    return (x, y) + sense(L, noise, rng, x, y)


#features
class Feature:
    """A feature in three forms: py(row) concrete, zf(v) symbolic, iv(ctx) interval.
    iv evaluates the feature for a HYPOTHESISED true position p over every true map that agrees
    with the fused perceived map on all cells the frames agree on (used by the GT-free monitor)."""
    def __init__(self, name, py, zf, iv):
        self.name, self.py, self.zf, self.iv = name, py, zf, iv


def _b(e): return z3.If(e, 1, 0)


def feature_library(L, level="rich"):
    n = L.n
    F = []
    # raw variables (the paper's "4D" style space)
    F.append(Feature("x", lambda r: r[0], lambda v: v.x, lambda c: (c.px, c.px)))
    F.append(Feature("y", lambda r: r[1], lambda v: v.y, lambda c: (c.py, c.py)))
    F.append(Feature("ex", lambda r: r[2], lambda v: v.ex, lambda c: (c.ex, c.ex)))
    F.append(Feature("ey", lambda r: r[3], lambda v: v.ey, lambda c: (c.ey, c.ey)))
    for cell in range(L.cells):
        F.append(Feature(f"m{cell % n}{cell // n}",
                         lambda r, cell=cell: r[4] >> cell & 1,
                         lambda v, cell=cell: _b(v.m[cell]),
                         lambda c, cell=cell: (c.mask >> cell & 1,) * 2))
    if level == "raw":
        return F

    #error-aware features (the paper's "2D + octagon" style space)
    def tb(x, y): return int(L.blocked(x, y))
    def mb(r, x, y): return int(mask_blocked(n, r[4], x, y))

    def iv_tb(c, x, y):            # true blockedness of (x,y) over all hypothesised true maps
        if not (0 <= x < n and 0 <= y < n): return (1, 1)
        if c.unc >> (y * n + x) & 1: return (0, 1)
        b = c.mask >> (y * n + x) & 1
        return (b, b)

    absz = lambda e: z3.If(e >= 0, e, -e)
    F += [
        Feature("dx", lambda r: r[2] - r[0], lambda v: v.ex - v.x, lambda c: (c.ex - c.px,) * 2),
        Feature("dy", lambda r: r[3] - r[1], lambda v: v.ey - v.y, lambda c: (c.ey - c.py,) * 2),
        Feature("adx", lambda r: abs(r[2] - r[0]), lambda v: absz(v.ex - v.x), lambda c: (abs(c.ex - c.px),) * 2),
        Feature("ady", lambda r: abs(r[3] - r[1]), lambda v: absz(v.ey - v.y), lambda c: (abs(c.ey - c.py),) * 2),
        Feature("pos_err", lambda r: max(abs(r[2] - r[0]), abs(r[3] - r[1])),
                lambda v: z3.If(absz(v.ex - v.x) >= absz(v.ey - v.y), absz(v.ex - v.x), absz(v.ey - v.y)),
                lambda c: (max(abs(c.ex - c.px), abs(c.ey - c.py)),) * 2),
    ]
    obst = sorted(L.obstacles)
    oset = {L.idx(*o) for o in obst}
    F.append(Feature("n_miss",                 # true obstacles perceived free (anywhere)
                     lambda r: sum(1 for c in oset if not r[4] >> c & 1),
                     lambda v: sum([_b(z3.Not(v.m[c])) for c in sorted(oset)] or [z3.IntVal(0)]),
                     lambda c: (0, bin(c.unc & ~c.mask).count("1"))))
    F.append(Feature("n_phantom",              # free cells perceived blocked (anywhere)
                     lambda r: sum(1 for c in range(L.cells) if c not in oset and r[4] >> c & 1),
                     lambda v: sum([_b(v.m[c]) for c in range(L.cells) if c not in oset] or [z3.IntVal(0)]),
                     lambda c: (0, bin(c.unc & c.mask).count("1"))))

    def near_py(r):
        x, y = r[0], r[1]
        return sum(1 for (ox, oy) in obst if max(abs(ox - x), abs(oy - y)) <= 1 and not r[4] >> L.idx(ox, oy) & 1)

    def near_z(v):
        terms = [_b(z3.And(absz(v.x - ox) <= 1, absz(v.y - oy) <= 1, z3.Not(v.m[L.idx(ox, oy)]))) for (ox, oy) in obst]
        return sum(terms) if terms else z3.IntVal(0)

    def near_iv(c):
        hi = 0
        for yy in range(max(0, c.py - 1), min(n, c.py + 2)):
            for xx in range(max(0, c.px - 1), min(n, c.px + 2)):
                k = yy * n + xx
                if c.unc >> k & 1 and not c.mask >> k & 1: hi += 1
        return (0, hi)
    F.append(Feature("near_miss", near_py, near_z, near_iv))

    for d in DIR_NAMES:
        ddx, ddy = DIRS[d]
        # relmiss_d: the TRUE neighbour in direction d is blocked, but the agent BELIEVES the
        # neighbour of its PERCEIVED cell in direction d is free (captures localisation + map errors)
        F.append(Feature(
            f"relmiss_{d}",
            lambda r, a=ddx, b=ddy: int(tb(r[0] + a, r[1] + b) == 1 and mb(r, r[2] + a, r[3] + b) == 0),
            lambda v, a=ddx, b=ddy: _b(z3.And(L.z3_blocked(v.x + a, v.y + b), z3.Not(v.m_at(v.ex + a, v.ey + b)))),
            lambda c, a=ddx, b=ddy: (0, 0) if mask_blocked(n, c.mask, c.ex + a, c.ey + b) else iv_tb(c, c.px + a, c.py + b)))
        F.append(Feature(
            f"relphantom_{d}",
            lambda r, a=ddx, b=ddy: int(tb(r[0] + a, r[1] + b) == 0 and mb(r, r[2] + a, r[3] + b) == 1),
            lambda v, a=ddx, b=ddy: _b(z3.And(z3.Not(L.z3_blocked(v.x + a, v.y + b)), v.m_at(v.ex + a, v.ey + b))),
            lambda c, a=ddx, b=ddy: (0, 0) if not mask_blocked(n, c.mask, c.ex + a, c.ey + b)
            else (1 - iv_tb(c, c.px + a, c.py + b)[1], 1 - iv_tb(c, c.px + a, c.py + b)[0])))
    rm = [f for f in F if f.name.startswith("relmiss_")]
    F.append(Feature("n_relmiss", lambda r: sum(f.py(r) for f in rm), lambda v: sum(f.zf(v) for f in rm),
                     lambda c: tuple(sum(f.iv(c)[i] for f in rm) for i in (0, 1))))
    return F


class IvCtx:
    """Context for interval feature evaluation: hypothesised true position (px, py), fused
    estimate (ex, ey, mask), and the bitmask `unc` of cells on which the frames disagree."""
    __slots__ = ("px", "py", "ex", "ey", "mask", "unc")

    def __init__(self, px, py, ex, ey, mask, unc):
        self.px, self.py, self.ex, self.ey, self.mask, self.unc = px, py, ex, ey, mask, unc
