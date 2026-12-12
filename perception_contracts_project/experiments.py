"""All experiments for the paper.  Writes results/*.csv and results/contracts.pkl.

  E1 synthesis grid   layouts x training noise x features x seeds
  E2 baselines        hand-written contracts: Z3 soundness, coverage, conformance
  E3 runtime          with vs without contract, agent never sees ground truth
  E4 redundancy       number of frames k
  E5 scaling          board size 5..8
  E6 sample sweep     number of observed pairs
  E7 random boards    robustness over random 5x5 obstacle layouts

usage: python3 experiments.py [--quick] [--jobs 2]
"""
import argparse, csv, os, pickle, time, random
from multiprocessing import Pool
import numpy as np
from gridworld import *
from cegis import *
from simulate import compare

LAYOUTS = ["open", "sparse", "corridor", "dense"]
TRAIN_NOISES = ["loc", "map", "mild", "heavy"]
OUT = "results"


def write_csv(name, rows):
    os.makedirs(OUT, exist_ok=True)
    if not rows: return
    keys = list(rows[0].keys())
    with open(f"{OUT}/{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow(r)
    print(f"wrote {OUT}/{name}.csv ({len(rows)} rows)", flush=True)


# one CEGIS job
def synth_job(args):
    lname, n, nz, level, seed, n_samples, max_rounds, with_gamma, tag = args
    L = make_layout(lname, n)
    try:
        res = cegis(L, NOISES[nz], n_samples=n_samples, level=level, seed=seed, max_rounds=max_rounds,
                    time_budget=900 if tag == "E5" else None)
    except Unknown as e:
        return dict(tag=tag, layout=lname, n=n, noise=nz, features=level, seed=seed, error=str(e)), None
    c = res["contract"]
    row = dict(tag=tag, layout=lname, n=n, obstacles=len(L.obstacles), noise=nz, features=level, seed=seed,
               n_samples=n_samples, verified=res["verified"], rounds=res["rounds"], time=round(res["time"], 2),
               t_learn=round(res["t_learn"], 2), t_verify=round(res["t_verify"], 2), leaves=c.size,
               n_cex=res["n_cex"], n_train=res["n_train"])
    if with_gamma:
        G = Gamma(L, level)
        g = coverage_vs_gamma(c, G)
        row.update(recall=round(g["recall"], 4), unsafe_admitted=g["unsafe_admitted"], gamma_safe=g["gamma_size"],
                   domain=g["domain"])
    ne = noise_eval(L, c, NOISES[nz])
    row.update(conformance=round(ne["conformance"], 4), safe_cov=round(ne["safe_cov"], 4),
               p_unsafe=round(ne["p_unsafe"], 4), noise_unsafe_admitted=ne["unsafe_admitted"])
    print(f"[{tag}] {lname} n={n} {nz} {level} s{seed}: rounds={res['rounds']} t={res['time']:.0f}s "
          f"leaves={c.size} verified={res['verified']}", flush=True)
    keep = dict(clf=c.clf, const=c.const, text=c.text, history=res["history"], layout=lname, n=n, noise=nz,
                level=level, seed=seed)
    return row, keep


def synth_job_wrapped(job):
    row, keep = synth_job(job)
    return row, keep, job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    seeds = [0] if a.quick else [0, 1]
    only = set(a.only.split(",")) if a.only else None
    run = lambda e: only is None or e in only
    os.makedirs(OUT, exist_ok=True)
    store_path = f"{OUT}/contracts.pkl"
    store = pickle.load(open(store_path, "rb")) if os.path.exists(store_path) else {}

    for ln in LAYOUTS:                      # precompute brute-force slices before forking
        for lv in ("rich", "raw"): Gamma(make_layout(ln), lv)

    jobs = []
    if run("E1"):
        jobs += [(ln, 5, nz, "rich", s, 400, 150, True, "E1") for ln in LAYOUTS for nz in TRAIN_NOISES for s in seeds
                 if s == 0 or nz != "heavy"]
        jobs += [(ln, 5, "mild", "raw", 0, 400, 60 if a.quick else 100, True, "E1") for ln in LAYOUTS]
    if run("E5"):
        jobs += [(f"random{s}_{n * n // 5}", n, "mild", "rich", 0, 400, 150, False, "E5")
                 for n in (5, 6, 7, 8) for s in (1,)]
    if run("E6"):
        jobs += [("sparse", 5, "mild", "rich", s, ns, 150, True, "E6") for ns in (50, 200, 800, 3200) for s in (0,)]
    if run("E7"):
        jobs += [(f"random{s}_5", 5, "mild", "rich", 0, 400, 150, True, "E7") for s in range(10, 16 if not a.quick else 12)]
    for (ln, n, *_rest) in jobs:
        if ln.startswith("random") and n == 5: Gamma(make_layout(ln, n), _rest[1])

    rows = {"E1": [], "E5": [], "E6": [], "E7": []}
    t0 = time.time()
    done_path = f"{OUT}/jobs.pkl"
    done = pickle.load(open(done_path, "rb")) if os.path.exists(done_path) else {}
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} synthesis jobs, {len(jobs) - len(todo)} already done", flush=True)
    with Pool(a.jobs) as pool:
        for j, (row, keep) in zip(todo, []): pass
        for row, keep, job in pool.imap_unordered(synth_job_wrapped, todo):
            done[job] = (row, keep)
            pickle.dump(done, open(done_path + ".tmp", "wb")); os.replace(done_path + ".tmp", done_path)
    for job in jobs:
        row, keep = done[job]
        rows[row["tag"]].append(row)
        if keep: store[(row["tag"], row["layout"], row["n"], row["noise"], row["features"], row["seed"], row.get("n_samples"))] = keep
    print(f"synthesis jobs done in {time.time() - t0:.0f}s", flush=True)
    pickle.dump(store, open(store_path, "wb"))
    for k in ("E1", "E5", "E6", "E7"):
        if rows[k]: write_csv({"E1": "synthesis", "E5": "scaling", "E6": "samples", "E7": "random_boards"}[k],
                              sorted(rows[k], key=lambda r: tuple(str(r.get(c)) for c in ("layout", "n", "noise", "features", "seed", "n_samples"))))

    def contract_for(tag, ln, n=5, nz="mild", lv="rich", seed=0, ns=400):
        k = store[(tag, ln, n, nz, lv, seed, ns)]
        L = make_layout(ln, n)
        if k["const"] is not None: return L, const_contract(k["const"])
        return L, tree_to_contract(k["clf"], feature_library(L, lv))

    # E2 baselines
    if run("E2"):
        out = []
        for ln in LAYOUTS:
            L = make_layout(ln); G = Gamma(L, "rich")
            cs = hand_contracts(L)
            if ("E1", ln, 5, "mild", "rich", 0, 400) in store: cs.append(contract_for("E1", ln)[1])
            for c in cs:
                cex = teacher(L, c, max_cex=1)
                g = coverage_vs_gamma(c, G)
                c.feats = feature_library(L, "rich")
                ne = noise_eval(L, c, NOISES["mild"])
                out.append(dict(layout=ln, contract=c.name if c.name != "learned" else "learned (CEGIS)",
                                sound=not cex, recall=round(g["recall"], 4), unsafe_admitted=g["unsafe_admitted"],
                                conformance_mild=round(ne["conformance"], 4), safe_cov_mild=round(ne["safe_cov"], 4)))
        write_csv("baselines", out)

    # E3 runtime comparison
    NEP = 200 if a.quick else 1000
    if run("E3"):
        out = []
        for ln in LAYOUTS:
            L, c = contract_for("E1", ln)
            for nz in TRAIN_NOISES:
                r = compare(L, NOISES[nz], c, n_episodes=NEP, k=5)
                for pol, v in r.items():
                    out.append(dict(layout=ln, test_noise=nz, policy=pol, k=5, episodes=NEP,
                                    **{kk: round(vv, 4) for kk, vv in v.items()}))
        write_csv("runtime", out)

    # E4 redundancy sweep
    if run("E4"):
        out = []
        for ln in ("sparse", "dense"):
            L, c = contract_for("E1", ln)
            for nz in ("mild", "heavy"):
                for k in (1, 3, 5, 7):
                    r = compare(L, NOISES[nz], c, policies=("fused", "pc", "shield"), n_episodes=NEP // 2, k=k)
                    for pol, v in r.items():
                        out.append(dict(layout=ln, test_noise=nz, k=k, policy=pol, **{kk: round(vv, 4) for kk, vv in v.items()}))
        write_csv("redundancy", out)

    # E7 runtime on random boards
    if run("E7") and rows["E7"]:
        out = []
        for row in rows["E7"]:
            if row.get("error"): continue
            L, c = contract_for("E7", row["layout"])
            r = compare(L, NOISES["mild"], c, policies=("raw", "fused", "pc"), n_episodes=NEP // 2, k=5)
            for pol, v in r.items():
                out.append(dict(layout=row["layout"], policy=pol, **{kk: round(vv, 4) for kk, vv in v.items()}))
        write_csv("random_runtime", out)
    print(f"all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
