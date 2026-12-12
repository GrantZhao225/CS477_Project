"""Narrated terminal demo of the whole pipeline (plain ASCII).

  python3 walkthrough.py                 # sparse board, mild noise
  python3 walkthrough.py --layout dense --noise heavy --step
"""
import argparse, random
from gridworld import *
from cegis import *
from simulate import fuse, pc_monitor, run_episode, compare


def board(L, true=None, est=None, mask=None):
    out = []
    for y in range(L.n):
        line = ""
        for x in range(L.n):
            t = (x, y) in L.obstacles
            p = mask is not None and bool(mask >> L.idx(x, y) & 1)
            ch = "#" if t and (mask is None or p) else ("m" if t else ("p" if p else "."))
            if (x, y) == L.goal: ch = "G"
            if est is not None and (x, y) == est: ch = "e"
            if true is not None and (x, y) == true: ch = "A"
            line += ch + " "
        out.append("   " + line)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="sparse"); ap.add_argument("--noise", default="mild")
    ap.add_argument("--step", action="store_true")
    a = ap.parse_args()
    pause = (lambda: input("\n   [Enter] ")) if a.step else (lambda: None)
    L, nz = make_layout(a.layout), NOISES[a.noise]

    print("== 1. The board (only the simulator knows it)\n")
    print(board(L, true=L.start))
    print("\n   A = true agent, # = obstacle, G = goal.  The agent receives perceived boards only:")
    print("   a perceived cell e and a perceived obstacle map (m = missed obstacle, p = phantom).")
    pause()

    print("\n== 2. Why perception errors matter")
    rng = random.Random(1)
    shown = 0
    while shown < 2:
        r = sample_pair(L, NOISES["heavy"], rng)
        if not is_safe(L, r):
            x, y, ex, ey, m = r
            mv = controller(L, ex, ey, m)
            print(f"\n   true cell {(x, y)}, perceived cell {(ex, ey)}, planned move {mv} -> "
                  f"true destination {(x + mv[0], y + mv[1])}: COLLISION")
            print(board(L, (x, y), (ex, ey), m)); shown += 1
    pause()

    print("\n== 3. Z3 checks the lazy contract 'accept everything'")
    cex = teacher(L, const_contract(True), max_cex=3)
    F = {f.name: f for f in feature_library(L, "rich")}
    for r in cex:
        print(f"   counterexample: gt={r[:2]} est={r[2:4]} missed={F['n_miss'].py(r)} phantoms={F['n_phantom'].py(r)}"
              f" -> move {controller(L, *r[2:])} is unsafe")
    pause()

    print("\n== 4. CEGIS: learner proposes, Z3 refutes, until Z3 proves the contract (unsat)")
    res = cegis(L, nz, verbose=True)
    c = res["contract"]
    print(f"\n   verified={res['verified']} after {res['rounds']} rounds, {res['time']:.0f}s")
    print("   " + c.text.replace("\n", "\n   "))
    g = coverage_vs_gamma(c, Gamma(L, "rich"))
    print(f"\n   brute force over {g['domain']} pairs: recall {g['recall']:.2f}, unsafe admitted {g['unsafe_admitted']}")
    pause()

    print("\n== 5. Runtime: the agent never sees the truth.  5 frames -> fused estimate + hypothesis set")
    rng = random.Random(3)
    x, y = L.start
    frames = [sense(L, nz, rng, x, y) for _ in range(5)]
    est, P, unc = fuse(L, frames, nz.R)
    print(f"   frames report positions {[f[:2] for f in frames]}; fused {est[:2]}; hypotheses {P}; "
          f"{bin(unc).count('1')} uncertain cells")
    print(f"   monitor verdict: {'GO' if pc_monitor(L, c, est, P, unc) else 'WAIT and re-sense'}")
    pause()

    print("\n== 6. 500 episodes with and without the contract")
    st = compare(L, nz, c, n_episodes=500, k=5)
    for pol, v in st.items():
        print(f"   {pol:7s} collision {v['collision']:6.1%}  goal {v['goal']:6.1%}  waits/ep {v['waits_per_ep']:.1f}")
    print("   (oracle uses the true state and is shown only as a reference)")


if __name__ == "__main__":
    main()
