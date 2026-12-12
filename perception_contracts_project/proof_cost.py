"""Time of ONE Z3 soundness proof of the hand-written contract n_relmiss = 0 as the board grows -> results/proof_cost.csv"""
import sys, time, csv; 
from cegis import *
rows=[]
for n in (5,6,7,8,10):
    L = make_layout(f"random1_{n*n//5}", n)
    c = [h for h in hand_contracts(L) if h.name=="no relative miss"][0]
    t=time.time()
    try: cex = teacher(L, c, max_cex=1, timeout_ms=600000); res = "proved" if not cex else "refuted"
    except Unknown: res="timeout"
    r=dict(n=n, obstacles=len(L.obstacles), proved=res, proof_time=round(time.time()-t,1)); print(r, flush=True); rows.append(r)
with open("results/proof_cost.csv","w",newline="") as fh:
    w=csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
