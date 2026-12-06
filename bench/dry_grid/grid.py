import sys, pickle, glob, itertools, statistics
data = []
for f in sorted(glob.glob(sys.argv[1] + '/feat*.pkl')): data += pickle.load(open(f, 'rb'))
L = sum(1 for d in data if d[0]); C = len(data) - L
rows = []
for A, R, W, ex in itertools.product([4, 6, 8, 12, 16], [1, 2, 3, 4, 6, 8], [256, 512, 2048], ['none', 'tech', 'tech+code']):
    lb = cb = ctok = 0; leads = []
    for looping, n, trip, feats in data:
        first = None; bites = 0
        for p, ms, tech, code in feats:
            if ex != 'none' and tech: continue
            if ex == 'tech+code' and code: continue
            sel = [m for m, d in ms if d <= W]
            if not sel: continue
            mb = max(sel); cnt = sum(1 for m in sel if m >= A)
            if mb >= A and cnt >= R and (mb - A) + (cnt - R) >= 3:
                bites += 1
                if first is None: first = p
        if looping:
            if first is not None: lb += 1; leads.append(trip - first)
        else:
            cb += bites > 0; ctok += bites
    rows.append((A, R, W, ex, 100*lb/L, 100*cb/C, statistics.median(leads) if leads else 0, ctok))
print(f"looping {L} clean {C}")
rows.sort(key=lambda r: (r[5], -r[4]))
best = []
for r in rows:
    if not best or r[4] > best[-1][4]: best.append(r)   # pareto frontier
print("Pareto frontier: A R W exempt | loop-hit% clean-hit% median-lead clean-bitten-tokens")
for r in best: print(f"{r[0]:3} {r[1]:2} {r[2]:5} {r[3]:9} | {r[4]:5.1f} {r[5]:5.2f} {r[6]:6} {r[7]}")
