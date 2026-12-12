"""Turn results/*.csv into paper/numbers.tex (macros) and paper/tables/*.tex."""
import csv, os, statistics as st

R = "results"
P = "paper"
os.makedirs(f"{P}/tables", exist_ok=True)


def read(n):
    with open(f"{R}/{n}.csv") as fh: return list(csv.DictReader(fh))


def f(x): return float(x)
def pct(x, d=1): return f"{100 * x:.{d}f}\\%"
def mean(xs): xs = list(xs); return sum(xs) / len(xs) if xs else float("nan")


S = read("synthesis"); B = read("baselines"); RT = read("runtime"); RD = read("redundancy")
SC = read("scaling"); SM = read("samples"); RB = read("random_boards"); RR = read("random_runtime")
LAY = ["open", "sparse", "corridor", "dense"]; NZ = ["loc", "map", "mild", "heavy"]
rich = [r for r in S if r["features"] == "rich"]
raw = [r for r in S if r["features"] == "raw"]
M = {}
M["NumRichRuns"] = len(rich)
M["NumRichVerified"] = sum(r["verified"] == "True" for r in rich)
M["MedRounds"] = f"{st.median(f(r['rounds']) for r in rich):.0f}"
M["MedTime"] = f"{st.median(f(r['time']) for r in rich):.0f}"
M["MaxTime"] = f"{max(f(r['time']) for r in rich):.0f}"
M["NumGammaPairs"] = f"{max(int(r['domain']) for r in rich):,}".replace(",", "{,}")
M["NumGammaPairsSparse"] = f"{int(next(r['domain'] for r in rich if r['layout'] == 'sparse')):,}".replace(",", "{,}")
M["RichUnsafeTotal"] = sum(int(r["unsafe_admitted"]) for r in rich)
M["RawMaxRounds"] = max(int(r["rounds"]) for r in raw)
M["RawNotConv"] = sum(r["verified"] != "True" for r in raw)
unv = [r for r in rich if r["verified"] != "True"]
M["UnverifiedRuns"] = len(unv)
M["UnverifiedNames"] = " and ".join(sorted(r["layout"] for r in unv))
M["UnverifiedUnsafe"] = " and ".join(str(r["unsafe_admitted"]) for r in sorted(unv, key=lambda r: r["layout"]))
M["RawUnsafe"] = f"{max(int(r['unsafe_admitted']) for r in raw):,}".replace(",", "{,}")

g = lambda lay, nz, pol, k: f(next(r[k] for r in RT if r["layout"] == lay and r["test_noise"] == nz and r["policy"] == pol))
avg = lambda nz, pol, k: mean(g(l, nz, pol, k) for l in LAY)
M["NumEpisodes"] = f"{int(RT[0]['episodes']):,}".replace(",", "{,}")
M["MaxFusedColl"] = pct(max(g(l, n, p, "collision") for l in LAY for n in NZ for p in ("raw", "fused")), 0)
M["MaxFusedOnly"] = pct(max(g(l, n, "fused", "collision") for l in LAY for n in NZ), 0)
M["MaxRawOnly"] = pct(max(g(l, n, "raw", "collision") for l in LAY for n in NZ), 0)
AC = read("assumption_check")[0]
M["PcCollTotal"] = AC["collisions"]; M["PcEpisodesTotal"] = f"{int(AC['episodes']):,}".replace(",", "{,}")
M["PcCollMax"] = pct(max(g(l, n, "pc", "collision") for l in LAY for n in NZ), 1)
M["PcGoalMin"] = pct(min(g(l, n, "pc", "goal") for l in LAY for n in NZ), 0)
for nz, tag in (("mild", "Mild"), ("heavy", "Heavy")):
    M[f"RawColl{tag}"] = pct(avg(nz, "raw", "collision"))
    M[f"FusedColl{tag}"] = pct(avg(nz, "fused", "collision"))
    M[f"PcColl{tag}"] = pct(avg(nz, "pc", "collision"), 2)
    M[f"PcGoal{tag}"] = pct(avg(nz, "pc", "goal"))
    M[f"PcWait{tag}"] = f"{avg(nz, 'pc', 'waits_per_ep'):.1f}"
    M[f"Assump{tag}"] = pct(avg(nz, "pc", "p_assump_fail"), 2)
exact = [b for b in B if b["contract"] in ("exact (no error)", "no missed obstacle")]
M["ExactRecall"] = pct(max(f(b["recall"]) for b in exact))
k7 = [r for r in RD if r["layout"] == "sparse" and r["test_noise"] == "heavy" and r["policy"] == "pc" and r["k"] == "7"]
M["PcGoalKSeven"] = pct(f(k7[0]["goal"]), 0)
M["NumRandomBoards"] = len(RB)
M["RandMedTime"] = f"{st.median(f(r['time']) for r in RB):.0f}"
M["RandPcColl"] = pct(mean(f(r["collision"]) for r in RR if r["policy"] == "pc"), 2)
M["RandFusedColl"] = pct(mean(f(r["collision"]) for r in RR if r["policy"] == "fused"))
smr = {int(r["n_samples"]): r for r in SM}
M["SampleRecallLo"] = f"{f(smr[min(smr)]['recall']):.2f}"; M["SampleRecallHi"] = f"{f(smr[max(smr)]['recall']):.2f}"
M["SampleTimeLo"] = f"{f(smr[min(smr)]['time']):.0f}"; M["SampleTimeHi"] = f"{f(smr[max(smr)]['time']):.0f}"
sc5 = next(r for r in SC if r["n"] == "5")
M["ScaleFiveTime"] = f"{f(sc5['time']):.0f}"
ns = sorted({int(r["n_samples"]) for r in SM})
M["SampleRange"] = f"{ns[0]} to {ns[-1]}"
if os.path.exists(f"{R}/extended.csv"):
    EX = read("extended")
    ok = [r for r in EX if r["verified"] == "True"]
    if len(ok) == len(EX):
        M["ExtendedAbs"] = "; with a larger budget both converge"
        M["ExtendedSentence"] = ("With a larger budget (up to 400 rounds, 50 counterexamples per round) both converge to verified "
                                 "contracts (" + ", ".join(f"{r['layout']}: {r['rounds']} rounds, {f(r['time']):.0f}\\,s, {r['leaves']} leaves, "
                                 f"{r['unsafe_admitted']} unsafe pairs admitted" for r in EX) + ").")
    else:
        M["ExtendedAbs"] = ""
        M["ExtendedSentence"] = ("Even with a larger budget (50 counterexamples per round, 1500\\,s) " +
                                 " and ".join(f"{r['layout']} {'converged' if r['verified'] == 'True' else 'did not converge'} ({r['rounds']} rounds)" for r in EX) + ".")
else:
    M["ExtendedSentence"] = ""; M["ExtendedAbs"] = ""
PCo = read("proof_cost")
M["ProofCostSentence"] = (f"Proving itself is not the bottleneck: a single Z3 proof that the compact contract \\texttt{{n\\_relmiss}}$=0$ is sound takes "
                          f"{PCo[0]['proof_time']}\\,s at 5$\\times$5 and {PCo[-1]['proof_time']}\\,s at {PCo[-1]['n']}$\\times${PCo[-1]['n']}. "
                          "The cost lies in the many rounds needed to repair large trees that still use raw cell variables.")
with open(f"{P}/numbers.tex", "w") as fh:
    for k, v in M.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------------------------------------------------------- Table: synthesis
def agg(rows):
    ver = sum(r["verified"] == "True" for r in rows)
    return (f"{ver}/{len(rows)}", f"{mean(f(r['rounds']) for r in rows):.1f}",
            f"{st.median(f(r['time']) for r in rows):.0f}", f"{mean(f(r['leaves']) for r in rows):.1f}",
            f"{mean(f(r['recall']) for r in rows):.2f}", f"{mean(f(r['conformance']) for r in rows):.3f}",
            f"{mean(f(r['safe_cov']) for r in rows):.3f}",
            f"{sum(int(r['unsafe_admitted']) for r in rows if r['verified'] == 'True')}")


lines = [r"\begin{table}[t]\centering\small",
         r"\caption{CEGIS synthesis on 5$\times$5 boards (means over runs; time is the median). \emph{Unsafe} is the number of unsafe pairs of $D_2$ admitted by the verified contracts, summed over runs (brute force, independent of Z3). Runs that hit the 150-round cap (heavy noise on corridor and dense) are unverified and excluded from that column; raw-feature runs stopped at 100 rounds. $^\dagger$Unverified raw candidates: their recall is not comparable, and they admit many unsafe pairs.}\label{tab:synth}",
         r"\begin{tabular}{llcrrrrrrr}\toprule",
         r" & group & verified & rounds & time (s) & leaves & recall $\Gamma$ & conform. & safe cov. & unsafe\\\midrule"]
for i, nz in enumerate(NZ):
    lines.append((r"\multirow{4}{*}{\rotatebox{90}{\scriptsize by noise}}" if False else "") +
                 f"{'rich' if i == 0 else ''} & train: {nz} & " + " & ".join(agg([r for r in rich if r["noise"] == nz])) + r"\\")
lines.append(r"\midrule")
for i, l in enumerate(LAY):
    lines.append(f"{'rich' if i == 0 else ''} & board: {l} & " + " & ".join(agg([r for r in rich if r["layout"] == l])) + r"\\")
lines.append(r"\midrule")
a = agg(raw)
ru = sum(int(r["unsafe_admitted"]) for r in raw)
lines.append(f"raw & train: mild & {a[0]} & {a[1]} & {a[2]} & {a[3]} & {a[4]}$^\\dagger$ & {a[5]} & {a[6]} & {ru:,}$^\\dagger$".replace(",", "{,}") + r"\\")
lines += [r"\bottomrule\end{tabular}\end{table}"]
open(f"{P}/tables/synthesis.tex", "w").write("\n".join(lines))

# ---------------------------------------------------------------- Table: baselines
names = []
for b in B:
    if b["contract"] not in names: names.append(b["contract"])
lines = [r"\begin{table}[t]\centering\small",
         r"\caption{Hand-written contracts versus the learned one (trained on mild noise). Soundness is decided by Z3 over all of $D$; recall is the fraction of safe pairs of $D_2$ admitted, and conformance is measured under mild noise (both averaged over the four boards).}\label{tab:base}",
         r"\begin{tabular}{lccccrr}\toprule",
         r"contract & open & sparse & corridor & dense & recall $\Gamma$ & conformance\\\midrule"]
for nm in names:
    rs = [b for b in B if b["contract"] == nm]
    snd = " & ".join(("sound" if next(b for b in rs if b["layout"] == l)["sound"] == "True" else r"\textbf{unsound}") for l in LAY)
    rec = mean(f(b["recall"]) for b in rs); con = mean(f(b["conformance_mild"]) for b in rs)
    disp = nm.replace("<=", r"$\le$").replace("n_relmiss", r"\texttt{n\_relmiss}")
    if nm == "no relative miss": disp = r"no relative miss (\texttt{n\_relmiss}$=0$)"
    lines.append(f"{disp} & {snd} & {rec:.3f} & {con:.3f}" + r"\\")
lines += [r"\bottomrule\end{tabular}\end{table}"]
open(f"{P}/tables/baselines.tex", "w").write("\n".join(lines))

# ---------------------------------------------------------------- Table: runtime
PL = [("raw", "no contract, 1 frame"), ("fused", "no contract, 5 frames fused"),
      ("pc", r"\textbf{contract monitor (no GT)}"), ("shield", "exact set shield (no GT)"),
      ("oracle", "contract with GT (reference)")]
lines = [r"\begin{table}[t]\centering\small",
         r"\caption{Closed-loop results averaged over the four boards: collision rate / goal rate per test-noise model, and waiting steps per episode. Only the oracle reads the true state.}\label{tab:rt}",
         r"\begin{tabular}{lccccr}\toprule",
         r"policy & loc & map & mild & heavy & waits (mild/heavy)\\\midrule"]
for pol, lab in PL:
    cells = [f"{100 * avg(n, pol, 'collision'):.1f} / {100 * avg(n, pol, 'goal'):.1f}" for n in NZ]
    lines.append(f"{lab} & " + " & ".join(cells) + f" & {avg('mild', pol, 'waits_per_ep'):.1f} / {avg('heavy', pol, 'waits_per_ep'):.1f}" + r"\\")
lines += [r"\bottomrule\end{tabular}\end{table}"]
open(f"{P}/tables/runtime.tex", "w").write("\n".join(lines))

# ---------------------------------------------------------------- Table: scaling
PCOST = {r["n"]: r for r in read("proof_cost")} if os.path.exists(f"{R}/proof_cost.csv") else {}
lines = [r"\begin{table}[t]\centering\small",
         r"\caption{Scaling on random boards with 20\% obstacles (mild noise, rich features, 900\,s budget per run). The last column is the time of a single Z3 proof that the hand-written contract \texttt{n\_relmiss}$=0$ is sound.}\label{tab:scale}",
         r"\begin{tabular}{rrcrrrrr}\toprule",
         r"$n$ & obstacles & CEGIS verified & rounds & time (s) & s/round & leaves & one proof (s)\\\midrule"]
for r in sorted(SC, key=lambda r: int(r["n"])):
    if r.get("error"): continue
    pcst = PCOST.get(r["n"], {}).get("proof_time", "--")
    lines.append(f"{r['n']} & {r['obstacles']} & {'yes' if r['verified'] == 'True' else 'no (budget)'} & {r['rounds']} & {f(r['time']):.0f} & {f(r['time']) / int(r['rounds']):.1f} & {r['leaves']} & {pcst}" + r"\\")
for nn, r in PCOST.items():
    if not any(x["n"] == nn for x in SC):
        lines.append(f"{nn} & {r['obstacles']} & -- & -- & -- & -- & -- & {r['proof_time']}" + r"\\")
lines += [r"\bottomrule\end{tabular}\end{table}"]
open(f"{P}/tables/scaling.tex", "w").write("\n".join(lines))
print("\n".join(f"{k} = {v}" for k, v in M.items()))
