import sys, json, numpy as np
sys.path.insert(0, "tools")
import draftcal_fit as F
def load(n):
    rr=[r for r in F.parse(f"/tmp/w2traces/{n}.bin") if r["wl"].startswith("real")]
    idx=[m for m in json.load(open(f"/tmp/w2traces/{n}.bin.idx.json")) if m["workload"].startswith("real")]
    return rr, idx
S,si=load("k7s"); T,ti=load("k7t")
tr=lambda rr: np.mean([r["acc"]+1 for r in rr])
dS=F.Data(S)
print("K=7 stock: realised tok/round %.4f IS-stock %.4f IS-pred(t=0.2) %.4f" % (tr(S), dS.mean_tok(None,'stock'), dS.mean_tok([0.2],'a')))
print("K=7 tau0.2: realised tok/round %.4f (%+.2f%% vs stock)" % (tr(T), 100*(tr(T)/tr(S)-1)))
for w in ("real_chat","real_code","real_mixed"):
    a=[r for r in S if r["wl"]==w]; b=[r for r in T if r["wl"]==w]; da=F.Data(a)
    tw=lambda idx: sum(m["tokens"]-1 for m in idx if m["workload"]==w)/sum((m["tokens"]-1)/m["decode"] for m in idx if m["workload"]==w)
    print(f"{w}: tok/round stock {tr(a):.4f} pred {da.mean_tok([0.2],'a'):.4f} tau {tr(b):.4f} ({100*(tr(b)/tr(a)-1):+.2f}%) | client tok/s stock {tw(si):.1f} tau {tw(ti):.1f} ({100*(tw(ti)/tw(si)-1):+.2f}%)")
