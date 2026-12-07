import sys, numpy as np, json
sys.path.insert(0, "tools")
import draftcal_fit as F
stock = [r for r in F.parse("/tmp/w2traces/real.bin") if r["wl"].startswith("real")]
on = F.parse("/tmp/w2traces/real_tau02.bin")
on = [r for r in on if r["wl"].startswith("real")]
def realised(rr):
    return np.mean([r["acc"] + 1 for r in rr])
ds = F.Data(stock)
print("stock trace seeds 1-24: realised tok/round %.4f, IS stock %.4f, IS predicted at t=0.2 %.4f" % (realised(stock), ds.mean_tok(None,"stock"), ds.mean_tok([0.2],"a")))
print("tau=0.2 trace seeds 1-24: realised tok/round %.4f  (rounds %d vs stock %d)" % (realised(on), len(on), len(stock)))
# draft widths
for nm, rr in (("stock", stock), ("tau0.2", on)):
    T = np.array([r["T"] for r in rr]); print(nm, "mean T %.3f" % T.mean(), "T dist", np.round(np.bincount(T, minlength=9)/len(T),3).tolist(),
      "accept/draft %.4f" % (sum(r["acc"] for r in rr)/max(1,sum(r["T"]-1 for r in rr))))
# q consistency on the tau trace: every kind==1 draft found in stored q with q>0, q sums to 1, sharper than stock
dn = F.Data(on)
print("tau trace: spec rounds with q holding every draft:", dn.R, "of", sum(1 for r in on if r["T"]>=2 and r["kind"]==1))
qs = np.exp(dn.L)[dn.mask]
print("stored q sums: min %.6f max %.6f; mean top-1 q tau %.3f vs stock %.3f" % (qs.sum(1).min(), qs.sum(1).max(), dn.top[dn.mask].mean(), ds.top[ds.mask].mean()))
# per-request tokens/round by workload
for w in ("real_chat","real_code","real_mixed"):
    a=[r for r in stock if r["wl"]==w]; b=[r for r in on if r["wl"]==w]
    print(w, "realised stock %.4f  tau %.4f  (%+.2f%%)" % (realised(a), realised(b), 100*(realised(b)/realised(a)-1)))
print("\nby width T: stock realised | IS-pred(t=0.2) on stock rounds | tau realised")
for T in range(2,9):
    a=[r for r in stock if r["T"]==T]; b=[r for r in on if r["T"]==T]
    if not a or not b: continue
    da=F.Data(a)
    print(f"T={T}: n {len(a):6d}/{len(b):6d}  stock {realised(a):.4f}  pred {da.mean_tok([0.2],'a'):.4f} ({100*(da.mean_tok([0.2],'a')/realised(a)-1):+.1f}%)  tau {realised(b):.4f} ({100*(realised(b)/realised(a)-1):+.1f}%)")
