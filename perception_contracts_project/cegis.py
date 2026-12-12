"""CEGIS for perception contracts: decision-tree learner + Z3 teacher, and evaluation helpers.

A perception contract PC(gt, gte) is sound when, for every pair in the verification domain
(true cell free, |position error| <= R_DOMAIN, ANY perceived obstacle map),

        PC(gt, gte)  AND  Inv(gt)  AND  move = controller(gte)   ==>   Inv(gt + move)

(formula (1) of Astorga et al., OOPSLA 2023).  The teacher asks Z3 for a model of the negation.
"""
import time, random, os
import numpy as np
import z3
from sklearn.tree import DecisionTreeClassifier
from gridworld import *

class Contract:
    """py(row) -> bool, zf(v) -> z3 Bool, X-matrix prediction, and interval acceptance."""
    def __init__(self, name, py, zf, size=None, text="", clf=None, feats=None, const=None, iv_ok=None):
        self.name, self.py, self.zf, self.size, self.text = name, py, zf, size, text
        self.clf, self.feats, self.const, self._iv_ok = clf, feats, const, iv_ok

    def predict_X(self, X):
        if self.const is not None: return np.full(len(X), self.const, dtype=bool)
        return self.clf.predict(X).astype(bool)

    def iv_accept(self, ctx):
        """Does PC hold for EVERY true state described by the interval context?"""
        if self.const is not None: return self.const
        if self._iv_ok is not None: return self._iv_ok(ctx)
        t, pos = self.clf.tree_, self.pos_class
        ivs = {}
        stack = [0]
        while stack:
            node = stack.pop()
            if t.children_left[node] == -1:
                if not (pos is not None and t.value[node][0][pos] > t.value[node][0].sum() / 2):
                    return False             
                continue
            fi = t.feature[node]
            if fi not in ivs: ivs[fi] = self.feats[fi].iv(ctx)
            lo, hi = ivs[fi]
            thr = t.threshold[node]
            if hi <= thr: stack.append(t.children_left[node])
            elif lo > thr: stack.append(t.children_right[node])
            else: stack += [t.children_left[node], t.children_right[node]]
        return True


def tree_to_contract(clf, feats, name="learned"):
    t = clf.tree_
    pos_class = list(clf.classes_).index(1) if 1 in clf.classes_ else None

    def leaf_pos(node):
        return pos_class is not None and t.value[node][0][pos_class] > t.value[node][0].sum() / 2

    def py(row):
        node = 0
        while t.children_left[node] != -1:
            node = t.children_left[node] if feats[t.feature[node]].py(row) <= t.threshold[node] else t.children_right[node]
        return leaf_pos(node)

    def zf(v):
        cache, paths = {}, []

        def fz(i):
            if i not in cache: cache[i] = feats[i].zf(v)
            return cache[i]

        def walk(node, conds):
            if t.children_left[node] == -1:
                if leaf_pos(node): paths.append(z3.And(*conds) if conds else z3.BoolVal(True))
                return
            thr = int(np.floor(t.threshold[node]))          # exact: all features are integers
            walk(t.children_left[node], conds + [fz(t.feature[node]) <= thr])
            walk(t.children_right[node], conds + [fz(t.feature[node]) > thr])
        walk(0, [])
        return z3.Or(*paths) if paths else z3.BoolVal(False)

    rules = []

    def describe(node, conds):
        if t.children_left[node] == -1:
            if leaf_pos(node): rules.append(" AND ".join(conds) if conds else "TRUE")
            return
        f, thr = feats[t.feature[node]].name, int(np.floor(t.threshold[node]))
        describe(t.children_left[node], conds + [f"{f} <= {thr}"])
        describe(t.children_right[node], conds + [f"{f} > {thr}"])
    describe(0, [])
    text = "PC holds when ANY of these is true:\n" + "\n".join(f"  ({i+1}) {r}" for i, r in enumerate(rules))
    c = Contract(name, py, zf, size=len(rules), text=text, clf=clf, feats=feats)
    c.pos_class = pos_class
    return c


def const_contract(val, name=None):
    return Contract(name or ("True" if val else "False"), lambda r: val, lambda v: z3.BoolVal(val),
                    size=int(val), text=str(val), const=val)


def hand_contracts(L):
    """Hand-written baselines expressed over the rich features."""
    F = {f.name: f for f in feature_library(L, "rich")}
    names = list(F)

    def mk(name, preds):         
        ops = {"<=": lambda a, b: a <= b, "==": lambda a, b: a == b}
        py = lambda r: all(ops[o](F[f].py(r), k) for f, o, k in preds)
        zf = lambda v: z3.And(*[ops[o](F[f].zf(v), k) for f, o, k in preds])
        cols = [(names.index(f), o, k) for f, o, k in preds]

        def ivok(ctx):        
            for f, o, k in preds:
                lo, hi = F[f].iv(ctx)
                if o == "<=" and hi > k: return False
                if o == "==" and not (lo == hi == k): return False
            return True
        c = Contract(name, py, zf, size=1, text=" AND ".join(f"{f} {o} {k}" for f, o, k in preds), iv_ok=ivok)
        c.predict_X = lambda X, cols=cols: np.all([(X[:, i] <= k) if o == "<=" else (X[:, i] == k) for i, o, k in cols], axis=0)
        return c

    return [
        const_contract(True, "trivial (True)"),
        mk("exact (no error)", [("pos_err", "==", 0), ("n_miss", "==", 0), ("n_phantom", "==", 0)]),
        mk("map-exact, pos<=1", [("pos_err", "<=", 1), ("n_miss", "==", 0), ("n_phantom", "==", 0)]),
        mk("no missed obstacle", [("pos_err", "==", 0), ("n_miss", "==", 0)]),
        mk("ball(1), no miss", [("pos_err", "<=", 1), ("n_miss", "==", 0)]),
        mk("no relative miss", [("n_relmiss", "==", 0)]),
    ]

class Unknown(Exception):
    pass


def teacher(L, contract, max_cex=20, timeout_ms=120000):
    """Search for pairs admitted by `contract` that break the invariant.
    Returns [] only if Z3 PROVES there is none (unsat); raises Unknown on timeout."""
    v = Z3Vars(L)
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*z3_domain(L, v))                    # Inv(gt) and the perception domain
    s.add(*z3_bfs_constraints(L, v))           # the planner's distance map on the perceived board
    s.add(contract.zf(v))                      # PC(gt, gte)
    s.add(z3.Not(z3_safe(L, v)))               # acting on gte leaves Inv
    cex = []
    while len(cex) < max_cex:
        r = s.check()
        if r == z3.unsat: break
        if r == z3.unknown:
            if not cex: raise Unknown(s.reason_unknown())
            break
        row = v.decode(s.model())
        cex.append(row)
        s.add(z3.Or(*[a != b for a, b in zip(v.all_scalars(), row[:4])],
                    *[v.m[c] != bool(row[4] >> c & 1) for c in range(L.cells)]))
    return cex



def feat_matrix(rows, feats):
    return np.array([[f.py(r) for f in feats] for r in rows], dtype=np.int16)


def learn(X, y):
    clf = DecisionTreeClassifier(criterion="entropy", random_state=0)  
    clf.fit(X, y)
    return clf


def cegis(L, noise, n_samples=400, level="rich", seed=0, max_rounds=150, verbose=False, gamma=None,
          max_cex=20, time_budget=None):
    rng = random.Random(seed)
    feats = feature_library(L, level)
    seen, rows, labels = set(), [], []

    def add(r, lab):
        if r in seen: return False
        seen.add(r); rows.append(r); labels.append(lab); return True

    for _ in range(n_samples):
        r = sample_pair(L, noise, rng)
        if in_domain(L, r): add(r, int(is_safe(L, r))) 
    n_init_pos = sum(labels)
    X = feat_matrix(rows, feats)

    t0 = time.time(); rounds = 0; n_cex = 0; history = []; t_learn = t_verify = 0.0
    contract = None
    while rounds < max_rounds and (time_budget is None or time.time() - t0 < time_budget):
        rounds += 1
        a = time.time()
        if sum(labels) == 0: contract = const_contract(False, "learned")
        elif len(set(labels)) == 1: contract = const_contract(True, "learned")
        else: contract = tree_to_contract(learn(X, np.array(labels)), feats)
        b = time.time()
        cex = teacher(L, contract, max_cex=max_cex)
        c = time.time()
        t_learn += b - a; t_verify += c - b
        h = dict(round=rounds, leaves=contract.size, cex=len(cex), n_train=len(rows))
        if gamma is not None:
            g = coverage_vs_gamma(contract, gamma)
            h.update(recall=g["recall"], unsafe_admitted=g["unsafe_admitted"])
        history.append(h)
        if verbose: print(f"  round {rounds}: leaves={contract.size} cex={len(cex)}", flush=True)
        if not cex:
            return dict(contract=contract, rounds=rounds, time=time.time() - t0, t_learn=t_learn,
                        t_verify=t_verify, n_cex=n_cex, n_train=len(rows), n_init_pos=n_init_pos,
                        verified=True, history=history, feats=feats)
        new = [r for r in cex if add(r, 0)]
        n_cex += len(new)
        if new: X = np.vstack([X, feat_matrix(new, feats)])
    return dict(contract=contract, rounds=rounds, time=time.time() - t0, t_learn=t_learn, t_verify=t_verify,
                n_cex=n_cex, n_train=len(rows), n_init_pos=n_init_pos, verified=False, history=history, feats=feats)

class Gamma:
    """Brute-force slice of the domain (map Hamming distance <= K, position error <= R_DOMAIN):
    every pair labelled safe/unsafe.  The safe pairs form (a slice of) the maximal contract Gamma."""
    def __init__(self, L, level="rich", K=2, cache_dir=".cache"):
        self.L, self.level = L, level
        feats = feature_library(L, level)
        key = f"{cache_dir}/gamma_{L.name}_{L.n}_{level}_{K}.npz"
        if os.path.exists(key):
            z = np.load(key)
            self.X, self.safe = z["X"], z["safe"]
            self.rows = None
        else:
            rows = hamming_domain(L, K)
            self.safe = np.array([is_safe(L, r) for r in rows])
            self.X = feat_matrix(rows, feats)
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(key, X=self.X, safe=self.safe)
            self.rows = rows


def coverage_vs_gamma(contract, G):
    acc = contract.predict_X(G.X)
    tp = int(np.sum(acc & G.safe)); fp = int(np.sum(acc & ~G.safe))
    ns = int(G.safe.sum())
    return dict(recall=tp / ns if ns else 1.0, unsafe_admitted=fp, gamma_size=ns, domain=len(G.safe))


def noise_eval(L, contract, noise, n=3000, seed=123):
    """In-distribution metrics on fresh frames of one noise model:
       conformance = P[PC(gt,gte)],  safe_cov = P[PC | safe],  p_unsafe = P[unsafe]."""
    rng = random.Random(seed)
    feats = contract.feats or feature_library(L, "rich")
    rows = [r for r in (sample_pair(L, noise, rng) for _ in range(n)) if in_domain(L, r)]
    safe = np.array([is_safe(L, r) for r in rows])
    acc = contract.predict_X(feat_matrix(rows, feats))
    return dict(conformance=float(acc.mean()),
                safe_cov=float(acc[safe].mean()) if safe.any() else 1.0,
                p_unsafe=float(1 - safe.mean()),
                unsafe_admitted=int(np.sum(acc & ~safe)))
