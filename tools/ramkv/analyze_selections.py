import sys, numpy as np
from collections import OrderedDict
BLK_BYTES = 4*1032; GBPS = 45e9
def load(path):
    a = np.fromfile(path, dtype=np.int32); i = 0; steps = []; cur = []; last = -1
    while i < len(a):
        cache, T, pas = a[i:i+3]; pos = a[i+3:i+3+T]; cnt = a[i+3+T:i+3+2*T]
        sel = a[i+3+2*T:i+3+2*T+T*512].reshape(T, 512); i += 3+2*T+T*512
        if cache <= last: steps.append(cur); cur = []
        last = cache; cur.append((int(cache), int(T), int(pas), pos.copy(), cnt.copy(), sel))
    if cur: steps.append(cur)
    return steps
def main(path):
    steps = load(path)
    steps = [s for s in steps if len(s) == 10]
    Ts = np.array([s[0][1] for s in steps]); p0 = steps[0][0][3][0]; pN = steps[-1][0][3][-1]
    print(f"{path}: {len(steps)} steps, positions {p0}..{pN}, mean T {Ts.mean():.2f}, T hist {np.bincount(Ts).tolist()}")
    # age histogram of selected blocks (all layers, all queries)
    edges = [0, 2048, 8192, 32768, 65536, 131072, 1<<30]; hist = np.zeros(len(edges)-1)
    reuse = []; uniq_frac = []
    prev = [None]*10
    for s in steps:
        for (c, T, pas, pos, cnt, sel) in s:
            u = set()
            for t in range(T):
                b = sel[t, :cnt[t]]; age = pos[t] - (4*b.astype(np.int64)+3)
                hist += np.histogram(age, bins=edges)[0]; u.update(b.tolist())
            uniq_frac.append(len(u) / max(1, int(cnt[:T].sum())))
            if prev[c] is not None: reuse.append(len(u & prev[c]) / len(u))
            prev[c] = u
    print("  age of selected blocks (tokens back): " + ", ".join(f"<{e//1024}K {h/hist.sum()*100:.1f}%" for e, h in zip(edges[1:-1], hist[:-1])) + f", older {hist[-1]/hist.sum()*100:.1f}%")
    print(f"  step-to-step reuse of a layer's block set: mean {np.mean(reuse)*100:.1f}%  p10 {np.percentile(reuse,10)*100:.1f}%")
    print(f"  unique blocks / (T x 512) within a step: mean {np.mean(uniq_frac)*100:.1f}%")
    step_us = None
    for G, gname in ((1, "4-token blocks"), (16, "64-token pages")):
      print(f"  --- cache unit: {gname} ---")
      for W in (65536, 131072, 196608):
        cold_per_step = []; seen = [set() for _ in range(10)]; novel = []
        caps = [c // G for c in (2048, 8192, 32768)]
        caches = {C: [OrderedDict() for _ in range(10)] for C in caps}
        miss = {C: [] for C in caches}
        for s in steps:
            tot = 0; nov = 0; m = {C: 0 for C in caches}
            for (c, T, pas, pos, cnt, sel) in s:
                u = set()
                for t in range(T):
                    b = sel[t, :cnt[t]]; u.update((b[(4*b.astype(np.int64)+3) < pos[t]-W] // G).tolist())
                tot += len(u); nov += len(u - seen[c]); seen[c] |= u
                for C, lay in caches.items():
                    od = lay[c]
                    for b in u:
                        if b in od: od.move_to_end(b)
                        else:
                            m[C] += 1; od[b] = 1
                            if len(od) > C: od.popitem(last=False)
            cold_per_step.append(tot); novel.append(nov)
            for C in caches: miss[C].append(m[C])
        us = lambda units: units*G*BLK_BYTES/GBPS*1e6
        cps = np.array(cold_per_step); half = len(steps)//2; ws = sum(len(x) for x in seen)
        print(f"  hot window {W//1024}K: cold units/step (10 layers) mean {cps.mean():.0f} p99 {np.percentile(cps,99):.0f} -> no cache {us(cps.mean()):.0f} us mean, {us(np.percentile(cps,99)):.0f} us p99; working set {ws*G*BLK_BYTES/2**20:.0f} MiB")
        for C in caches:
            mm = np.array(miss[C]); ss = mm[half:]
            print(f"     LRU {C*10*G*BLK_BYTES/2**20:5.0f} MiB: miss units/step mean {mm.mean():6.1f} (2nd half {ss.mean():6.1f}, p99 {np.percentile(ss,99):6.0f}) -> {us(ss.mean()):6.1f} us mean, {us(np.percentile(ss,99)):6.1f} us p99; hit {100*(1-mm.sum()/max(1,cps.sum())):.1f}%")
        nv = np.array(novel); print(f"     first-touch cold units/step: mean {nv.mean():.1f}, 2nd half {nv[half:].mean():.1f} -> {us(nv[half:].mean()):.1f} us")
for p in sys.argv[1:]: main(p)
