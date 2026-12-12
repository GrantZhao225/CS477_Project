# Perception Contracts for Safe Board-Game Navigation

A complete Python prototype of perception contracts (Astorga, Hsieh, Madhusudan & Mitra, OOPSLA 2023)
for an agent that navigates a board with obstacles. The agent plans on what it **perceives**, safety is
judged on the **true** board, and at runtime the agent **never sees the true board**.

* **World** (`gridworld.py`): n×n board, obstacles, goal. Ground truth `gt = (x, y)`; the true obstacle set
  belongs to the scenario and is known only to the simulator. Estimate `gte = (ex, ey, M)`: perceived cell
  plus a perceived obstacle map (one bit per cell). Controller = BFS shortest path on the perceived board
  from the perceived cell; the move is applied to the true cell. Invariant: the true agent is on the board
  and not on a true obstacle.
* **Synthesis** (`cegis.py`): a decision tree (entropy, pure leaves) proposes a contract over
  error-aware features; Z3 checks formula (1) of the paper against an **exact** encoding of the BFS
  planner (Bellman equations, proven unique) over **all 2^25 perceived maps** and returns counterexamples.
  The loop stops only when Z3 returns `unsat` (a timeout is never treated as verified).
* **Runtime without ground truth** (`simulate.py`): the agent gets k perception frames per step, fuses
  them, builds the set of true states consistent with the frames, and accepts the planned move only if the
  contract holds for **every** such state (interval evaluation of the tree). Otherwise it waits and
  re-senses. Collisions then require the truth to fall outside that set (Theorem 1 in the paper).
* **Comparison**: `raw` (1 frame, no contract), `fused` (k frames, no contract), `pc` (contract
  monitor, no ground truth), `shield` (exact one-step set shield, no ground truth), `oracle` (contract
  checked with ground truth, reference only).

## Run
```
pip install z3-solver scikit-learn numpy matplotlib
python3 test_pcgrid.py          # 7 tests: Python/Z3 agreement, BFS uniqueness, teacher, brute-force
                                #   soundness, interval soundness, monitor ignores true board, no collisions
python3 walkthrough.py --step   # narrated demo (good for a presentation)
python3 experiments.py --jobs 2 # full grid -> results/*.csv (about 1-2 h on 2 cores; --quick for a short run)
python3 visualize.py            # figures -> figures/
python3 gen_tables.py           # results
```

## Files
| File | Purpose |
|---|---|
| `gridworld.py` | board, perception model, BFS planner (Python + Z3), invariant, features (Python, Z3, interval forms) |
| `cegis.py` | contracts, decision-tree learner, Z3 teacher, CEGIS loop, brute-force Γ, coverage/conformance |
| `simulate.py` | frame fusion, hypothesis sets, ground-truth-free monitor, set shield, episodes, comparison |
| `experiments.py` | E1 synthesis grid, E2 baselines, E3 runtime, E4 frames k, E5 scaling, E6 samples, E7 random boards |
| `visualize.py` | paper figures |
| `gen_tables.py` | numbers and LaTeX tables from the CSVs |
| `test_pcgrid.py` | test suite |
| `walkthrough.py` | terminal demo |

## Error models (per frame)
| name | position error R | p_pos | p_miss | p_false |
|---|---|---|---|---|
| loc | 1 | 0.40 | 0 | 0 |
| map | 0 | 0 | 0.15 | 0.03 |
| mild | 1 | 0.25 | 0.08 | 0.02 |
| heavy | 2 | 0.45 | 0.20 | 0.05 |

## Limitations
One-step invariant (no relaxed invariant or latent variables); simulated, independent perception frames;
contracts are trained per board scenario; scaling limited by the explicit Bellman encoding (tested to 8×8).
