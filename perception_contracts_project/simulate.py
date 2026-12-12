"""Closed-loop episodes in which the agent NEVER sees the true board.

Information flow per time step
    simulator (knows true cell + true obstacles)  --k frames-->  agent
    agent: fuse frames -> estimate g^ ; controller(g^) -> move ; [monitor(frames) -> go / wait]
    simulator applies the move to the TRUE cell and checks for a collision.

Only the simulator touches the ground truth; it is passed to policies solely for logging
(the 'oracle' policy is the one exception and is labelled as a non-deployable reference).

Policies
    raw        single frame, act on it (no contract)
    fused      k frames fused by majority vote, act on it (no contract)
    pc         fused + perception-contract monitor evaluated WITHOUT ground truth:
               the contract must hold for every true state consistent with the frames
               (interval evaluation of the decision tree, see Contract.iv_accept)
    shield     fused + exact one-step set shield (no contract; reference for the GT-free optimum)
    oracle     fused + PC(gt, g^) checked with the TRUE state (needs ground truth; reference only)
"""
import random
from collections import Counter
from gridworld import *
from cegis import Contract


def quorum(k):
    """Votes needed to treat a reading as certain: unanimity for k=3, k-1 for k=5, k-2 for k=7."""
    return k - max(0, (k - 1) // 2 - 1)


def fuse(L, frames, R_spec=1):
    """Fuse k frames.  Returns the fused estimate (majority vote), the hypothesis set P of true
    positions, and the bitmask `unc` of cells whose perceived value is uncertain.
    * a cell is certain if at least quorum(k) frames agree on it, otherwise uncertain;
    * if at least quorum(k) frames report the same position, P is that cell; otherwise P is every
      cell within the sensor's specified error bound R_spec of EVERY reported position
      (set-membership estimation: the true cell is always in it if each frame respects R_spec)."""
    k, q = len(frames), quorum(len(frames))
    cnt = Counter((f[0], f[1]) for f in frames)
    top = max(cnt.values())
    ex, ey = next((f[0], f[1]) for f in frames if cnt[(f[0], f[1])] == top)
    mask = unc = 0
    for c in range(L.cells):
        ones = sum(f[2] >> c & 1 for f in frames)
        if 2 * ones > k or (2 * ones == k and frames[0][2] >> c & 1): mask |= 1 << c
        if max(ones, k - ones) < q: unc |= 1 << c
    if top >= q:
        P = [(ex, ey)]
    else:
        P = [(px, py) for px in range(L.n) for py in range(L.n)
             if all(max(abs(px - f[0]), abs(py - f[1])) <= R_spec for f in frames)] or sorted(cnt)
    return (ex, ey, mask), P, unc


def hypotheses(L, est, P, unc):
    """True positions the agent cannot rule out.  A position that is certainly blocked in the
    fused map cannot be the true one (the true agent is on a free cell, by the invariant)."""
    ex, ey, mask = est
    out = []
    for (px, py) in P:
        k = L.idx(px, py)
        if (mask >> k & 1) and not (unc >> k & 1): continue
        out.append((px, py))
    return out


def pc_monitor(L, contract, est, P, unc):
    """GT-free contract check: accept iff PC(h, est) holds for every hypothesised true state h."""
    ex, ey, mask = est
    H = hypotheses(L, est, P, unc)
    if not H: return False
    for (px, py) in H:
        if max(abs(px - ex), abs(py - ey)) > R_DOMAIN: return False   # outside the verified domain
        if not contract.iv_accept(IvCtx(px, py, ex, ey, mask, unc)): return False
    return True


def set_shield(L, est, P, unc):
    """Exact one-step shield: the planned move is safe in every true state consistent with the frames."""
    ex, ey, mask = est
    dx, dy = controller(L, ex, ey, mask)
    if (dx, dy) == (0, 0): return True
    for (px, py) in hypotheses(L, est, P, unc):
        nx, ny = px + dx, py + dy
        if not L.inb(nx, ny): return False
        k = L.idx(nx, ny)
        if (unc >> k & 1) or (mask >> k & 1): return False
    return True


def assumption_holds(L, x, y, P, unc, mask):
    """Logging only: is the true state inside the agent's hypothesis set?"""
    if (x, y) not in P: return False
    diff = (mask ^ L.true_mask) & ~unc & ((1 << L.cells) - 1)
    return diff == 0


def run_episode(L, noise, policy, contract=None, k=3, seed=0, max_steps=40, R_spec=None):
    rng = random.Random(seed)
    R_spec = noise.R if R_spec is None else R_spec      # the sensor's datasheet bound, not ground truth
    x, y = L.start
    steps, outcome = [], "timeout"
    for t in range(max_steps):
        if (x, y) == L.goal:
            outcome = "goal"; break
        nf = 1 if policy == "raw" else k
        frames = [sense(L, noise, rng, x, y) for _ in range(nf)]       # simulator -> agent
        est, P, unc = fuse(L, frames, R_spec)
        if policy in ("raw", "fused"): go = True
        elif policy == "pc": go = pc_monitor(L, contract, est, P, unc)
        elif policy == "shield": go = set_shield(L, est, P, unc)
        elif policy == "oracle": go = bool(contract.py((x, y) + est))   # uses ground truth!
        else: raise ValueError(policy)
        dx, dy = controller(L, *est) if go else (0, 0)
        nx, ny = x + dx, y + dy
        collided = L.blocked(nx, ny)                                   # judged by the simulator
        steps.append(dict(t=t, true=(x, y), est=est[:2], mask=est[2], move=(dx, dy), go=go,
                          collided=collided, A=assumption_holds(L, x, y, P, unc, est[2]),
                          unsafe_est=not is_safe(L, (x, y) + est)))
        if collided:
            outcome = "collision"; break
        x, y = nx, ny
    else:
        if (x, y) == L.goal: outcome = "goal"
    return dict(steps=steps, outcome=outcome, final=(x, y))


def compare(L, noise, contract, policies=("raw", "fused", "pc", "shield", "oracle"), n_episodes=500,
            k=3, max_steps=40, seed0=0):
    out = {}
    for pol in policies:
        o = Counter(); waits = steps = A_bad = goal_steps = unsafe_est = 0
        for s in range(seed0, seed0 + n_episodes):
            ep = run_episode(L, noise, pol, contract, k=k, seed=s, max_steps=max_steps)
            o[ep["outcome"]] += 1
            waits += sum(not st["go"] for st in ep["steps"])
            steps += len(ep["steps"])
            A_bad += sum(not st["A"] for st in ep["steps"])
            unsafe_est += sum(st["unsafe_est"] for st in ep["steps"])
            if ep["outcome"] == "goal": goal_steps += len(ep["steps"])
        out[pol] = dict(goal=o["goal"] / n_episodes, collision=o["collision"] / n_episodes,
                        timeout=o["timeout"] / n_episodes, waits_per_ep=waits / n_episodes,
                        steps_to_goal=goal_steps / max(1, o["goal"]),
                        p_assump_fail=A_bad / max(1, steps), p_unsafe_est=unsafe_est / max(1, steps))
    return out
