"""Test suite.  Run:  python3 test_pcgrid.py   (or pytest test_pcgrid.py)

A  Python and Z3 versions of controller, safety and every feature agree
B  the Bellman encoding of BFS has a unique solution
C  the teacher rejects unsound contracts and proves sound ones
D  a learned contract admits no unsafe pair (brute force, independent of Z3)
E  interval evaluation is sound: if the true state is in the hypothesis set, the true feature
   value lies in the interval, and an accepting monitor implies PC(gt, gte)
F  the runtime monitor does not depend on the true board (same answer for any obstacle layout)
G  with the contract monitor and its assumption satisfied, episodes never collide
"""
import random, pickle, os
import z3
from gridworld import *
from cegis import *
from simulate import fuse, pc_monitor, hypotheses, assumption_holds, run_episode

_CACHE = {}


def learned(name="sparse"):
    if name not in _CACHE:
        L = make_layout(name)
        _CACHE[name] = (L, cegis(L, NOISES["mild"], n_samples=300, seed=0)["contract"])
    return _CACHE[name]


def test_A_python_z3_agree():
    for name in ("sparse", "dense"):
        L = make_layout(name); rng = random.Random(7)
        v = Z3Vars(L); dx, dy = z3_controller(L, v); feats = feature_library(L, "rich")
        s = z3.Solver(); s.add(z3_bfs_constraints(L, v))
        for _ in range(60):
            r = sample_pair(L, NOISES["heavy"], rng)
            if rng.random() < 0.3: r = r[:4] + (rng.getrandbits(L.cells),)
            s.push()
            s.add(v.x == r[0], v.y == r[1], v.ex == r[2], v.ey == r[3],
                  *[v.m[c] == bool(r[4] >> c & 1) for c in range(L.cells)])
            assert s.check() == z3.sat
            m = s.model()
            assert (m.eval(dx).as_long(), m.eval(dy).as_long()) == controller(L, *r[2:])
            assert z3.is_true(m.eval(z3_safe(L, v))) == is_safe(L, r)
            for f in feats:
                assert m.eval(f.zf(v), model_completion=True).as_long() == f.py(r), f.name
            s.pop()


def test_B_bfs_unique():
    L = make_layout("corridor"); rng = random.Random(3); v = Z3Vars(L)
    s = z3.Solver(); s.add(z3_bfs_constraints(L, v))
    for _ in range(40):
        m = rng.getrandbits(L.cells) & rng.getrandbits(L.cells)
        d = bfs_dist(L.n, L.goal, m)
        s.push(); s.add(*[v.m[c] == bool(m >> c & 1) for c in range(L.cells)])
        s.add(z3.Or(*[v.d[c] != d[c] for c in range(L.cells)]))
        assert s.check() == z3.unsat
        s.pop()


def test_C_teacher():
    L = make_layout("sparse")
    hc = {c.name: c for c in hand_contracts(L)}
    cex = teacher(L, hc["trivial (True)"])
    assert cex and all(not is_safe(L, r) for r in cex)          # counterexamples are real
    assert teacher(L, hc["exact (no error)"]) == []
    assert teacher(L, hc["no relative miss"]) == []
    assert teacher(L, hc["map-exact, pos<=1"]) != []           # localisation error alone can crash


def test_D_bruteforce_sound():
    L, c = learned("sparse")
    assert coverage_vs_gamma(c, Gamma(L, "rich"))["unsafe_admitted"] == 0


def test_E_interval_sound():
    L, c = learned("sparse"); feats = c.feats; rng = random.Random(11)
    checked = accepted = 0
    for _ in range(3000):
        x, y = rng.choice(L.free_cells())
        frames = [sense(L, NOISES["heavy"], rng, x, y) for _ in range(3)]
        est, P, unc = fuse(L, frames, 2)
        if not assumption_holds(L, x, y, P, unc, est[2]): continue
        checked += 1
        ctx = IvCtx(x, y, est[0], est[1], est[2], unc)
        row = (x, y) + est
        for f in feats:
            lo, hi = f.iv(ctx)
            assert lo <= f.py(row) <= hi, f.name
        if pc_monitor(L, c, est, P, unc):
            accepted += 1
            assert c.py(row) and is_safe(L, row)
    assert checked > 500 and accepted > 50


def test_F_monitor_ignores_true_board():
    L, c = learned("sparse"); rng = random.Random(5)
    other = Layout(L.n, frozenset({(0, 4), (3, 1), (2, 3)}), L.goal, L.start, "other")
    for _ in range(500):
        x, y = rng.choice(L.free_cells())
        frames = [sense(L, NOISES["mild"], rng, x, y) for _ in range(5)]
        est, P, unc = fuse(L, frames, 1)
        assert pc_monitor(L, c, est, P, unc) == pc_monitor(other, c, est, P, unc)


def test_G_no_collision_when_assumption_holds():
    L, c = learned("sparse")
    for s in range(300):
        ep = run_episode(L, NOISES["mild"], "pc", c, k=5, seed=s)
        for st in ep["steps"]:
            if st["go"] and st["A"]: assert not st["collided"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name, flush=True)
