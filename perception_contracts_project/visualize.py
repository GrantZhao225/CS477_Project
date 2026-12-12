"""Figures for the paper (vector PDF + PNG) -> figures/.

  python3 visualize.py scenarios cegis      # need only the code
  python3 visualize.py runtime redundancy   # need results/*.csv from experiments.py
  python3 visualize.py                      # all
"""
import sys, os, csv, random, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from gridworld import *
from cegis import *

OUT = "figures"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  
INK, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2"
POL = [("raw", "no contract, 1 frame"), ("fused", "no contract, fused"),
       ("pc", "contract monitor (no GT)"), ("shield", "set shield (no GT)"), ("oracle", "contract w/ GT (ref.)")]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# board drawing
def draw_board(ax, L, row, title):
    x, y, ex, ey, mask = row
    n = L.n
    for cx in range(n):
        for cy in range(n):
            t = (cx, cy) in L.obstacles
            p = bool(mask >> L.idx(cx, cy) & 1)
            if t and p: ax.add_patch(Rectangle((cx, cy), 1, 1, fc="#3a3a3a", ec="white"))
            elif t and not p: ax.add_patch(Rectangle((cx, cy), 1, 1, fc="#d9d9d9", ec="#3a3a3a", hatch="////", lw=0.8))
            elif p: ax.add_patch(Rectangle((cx, cy), 1, 1, fc="white", ec="#3a3a3a", ls=":", lw=1.0))
    gx, gy = L.goal
    ax.add_patch(Rectangle((gx, gy), 1, 1, fc="#cdeedd", ec="none"))
    ax.text(gx + .5, gy + .5, "G", ha="center", va="center", color="#006c10", fontsize=9, weight="bold")
    for k in range(n + 1):
        ax.plot([0, n], [k, k], color=GRID, lw=.6, zorder=0); ax.plot([k, k], [0, n], color=GRID, lw=.6, zorder=0)
    dx, dy = controller(L, ex, ey, mask)
    safe = inv(L, x + dx, y + dy)
    ax.plot(x + .5, y + .5, "o", color=SER[0], ms=9, zorder=5)
    if (ex, ey) != (x, y):
        ax.plot(ex + .5, ey + .5, "o", mfc="none", mec=SER[1], mew=1.6, ms=9, zorder=5)
    if (dx, dy) != (0, 0):
        ax.annotate("", (ex + .5 + .8 * dx, ey + .5 + .8 * dy), (ex + .5, ey + .5),
                    arrowprops=dict(arrowstyle="->", color=SER[1], lw=1.4, ls="--"), zorder=6)
        ax.annotate("", (x + .5 + .8 * dx, y + .5 + .8 * dy), (x + .5, y + .5),
                    arrowprops=dict(arrowstyle="->", color=SER[0] if safe else "#d03238", lw=1.8), zorder=6)
        if not safe: ax.plot(x + dx + .5, y + dy + .5, "X", color="#d03238", ms=11, zorder=7)
    ax.set_xlim(-.05, n + .05); ax.set_ylim(n + .05, -.05); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=8, color=INK)


def fig_scenarios():
    L = make_layout("sparse")
    T = L.true_mask
    rng = random.Random(4)
    want = {"loc": None, "miss": None, "ok": None}
    cells = L.free_cells()
    for _ in range(200000):
        x, y = rng.choice(cells)
        if want["loc"] is None:
            ex, ey = x + rng.choice([-1, 0, 1]), y + rng.choice([-1, 0, 1])
            mv = controller(L, ex, ey, T) if L.inb(ex, ey) else (0, 0)
            if L.inb(ex, ey) and (ex, ey) != (x, y) and (x + mv[0], y + mv[1]) in L.obstacles:
                want["loc"] = (x, y, ex, ey, T); continue
        if want["miss"] is None:
            o = rng.choice(sorted(L.obstacles)); m = T ^ (1 << L.idx(*o))
            if not is_safe(L, (x, y, x, y, m)): want["miss"] = (x, y, x, y, m); continue
        if want["ok"] is None:
            ex, ey = x + rng.choice([-1, 1]), y + rng.choice([-1, 1])
            o = rng.choice(sorted(L.obstacles)); m = T ^ (1 << L.idx(*o)) ^ (1 << L.idx(rng.randrange(5), rng.randrange(5)))
            r = (x, y, ex, ey, m)
            if L.inb(ex, ey) and m & ~T and T & ~m and is_safe(L, r) and controller(L, ex, ey, m) != (0, 0):
                want["ok"] = r
        if all(want.values()): break
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.3))
    draw_board(axs[0], L, want["loc"], "(a) localisation error: crash")
    draw_board(axs[1], L, want["miss"], "(b) missed obstacle: crash")
    draw_board(axs[2], L, want["ok"], "(c) several errors: tolerated")
    fig.text(0.5, 0.0, "filled = true agent;  ring = perceived position;  dashed arrow = planned move;  "
             "solid arrow = executed move;\nhatched = obstacle perceived free (miss);  dotted = free cell perceived "
             "blocked (phantom);  dark = obstacle perceived correctly", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_scenarios")
    return want


def fig_cegis():
    L = make_layout("sparse")
    G = Gamma(L, "rich")
    res = cegis(L, NOISES["mild"], level="rich", seed=0, gamma=G)
    H = res["history"]
    r = [h["round"] for h in H]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 1.8))
    axs[0].bar(r, [h["cex"] for h in H], color=SER[1], width=.7)
    axs[0].set_title("Z3 counterexamples", fontsize=8); axs[0].set_xlabel("CEGIS round")
    axs[1].plot(r, [h["leaves"] for h in H], color=SER[0], lw=2, marker="o", ms=4)
    axs[1].set_title("contract leaves", fontsize=8); axs[1].set_xlabel("CEGIS round")
    axs[2].plot(r, [h["unsafe_admitted"] for h in H], color="#d03238", lw=2, marker="s", ms=4)
    axs[2].set_yscale("symlog", linthresh=10)
    axs[2].set_title("unsafe pairs admitted", fontsize=8); axs[2].set_xlabel("CEGIS round")
    for a in axs: a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_cegis")
    with open(f"{OUT}/cegis_trace.txt", "w") as fh:
        fh.write(res["contract"].text + "\n")
        for h in H: fh.write(str(h) + "\n")
    print(res["contract"].text)
    return res


def read(name):
    with open(f"results/{name}.csv") as fh: return list(csv.DictReader(fh))


def fig_runtime():
    rows = read("runtime")
    lays = ["open", "sparse", "corridor", "dense"]
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 3.6), sharex=True)
    w = .16
    for j, nz in enumerate(["mild", "heavy"]):
        for i, (metric, lab) in enumerate([("collision", "collision rate"), ("goal", "goal reached")]):
            a = axs[i, j]
            for p, (pol, plab) in enumerate(POL):
                vals = [float(next(r[metric] for r in rows if r["layout"] == ln and r["test_noise"] == nz
                                   and r["policy"] == pol)) for ln in lays]
                xs = np.arange(len(lays)) + (p - 2) * w
                a.bar(xs, vals, w * .9, color=SER[p], label=plab)
                if metric == "collision" and pol == "pc":
                    for xx, vv in zip(xs, vals):
                        a.text(xx, vv + 0.01, f"{100 * vv:.1f}%", ha="center", va="bottom", fontsize=5.5, color=INK, rotation=90)
            a.set_xticks(np.arange(len(lays))); a.set_xticklabels(lays)
            a.set_ylim(0, 1.0 if metric == "goal" else max(0.05, a.get_ylim()[1]))
            a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
            a.set_ylabel(lab) if j == 0 else None
            if i == 0: a.set_title(f"test noise: {nz} (k = 5 frames)", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, fontsize=6.3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig_runtime")


def fig_redundancy():
    rows = read("redundancy")
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.9), sharey=True)
    pols = [("fused", 1), ("shield", 3), ("pc", 2)]
    labs = {"fused": "no contract, fused", "pc": "contract monitor", "shield": "set shield"}
    for j, nz in enumerate(["mild", "heavy"]):
        for i, metric in enumerate(["collision", "goal"]):
            a = axs[2 * j + i]
            for pol, si in pols:
                rr = sorted([r for r in rows if r["layout"] == "sparse" and r["test_noise"] == nz and r["policy"] == pol],
                            key=lambda r: int(r["k"]))
                a.plot([int(r["k"]) for r in rr], [float(r[metric]) for r in rr], color=SER[si], lw=2, marker="o", ms=4,
                       label=labs[pol])
            a.set_xticks([1, 3, 5, 7]); a.set_xlabel("frames per step k")
            a.set_title(f"{metric} ({nz})", fontsize=8); a.grid(axis="y", color=GRID, lw=.6)
            a.set_ylim(-0.02, 1.02)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_redundancy")


if __name__ == "__main__":
    which = sys.argv[1:] or ["scenarios", "cegis", "runtime", "redundancy"]
    for w in which: globals()[f"fig_{w}"]()
