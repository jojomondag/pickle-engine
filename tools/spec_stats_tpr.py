#!/usr/bin/env python3
# usage: tools/spec_stats_tpr.py results/ab-<tag>   (ab-real run with --env-a/--env-b PICKLE_SPEC_STATS=1)
import re, sys, glob, collections
# tokens/round and mean round time per side from PICKLE_SPEC_STATS=1 server logs of an ab-real run
agg = collections.defaultdict(lambda: [0, 0, 0.0, 0, 0])  # rounds, tokens, us*rounds, forced rounds, forced tokens
for f in sorted(glob.glob(sys.argv[1] + ".*.server.log")):
    side = re.search(r"\.\d+([AB])\.server\.log", f).group(1)
    lines = re.findall(r"spec stats(.*)", open(f, errors="replace").read())
    lines = lines[1:]   # drop the warmup request
    for line in lines:
        for m in re.finditer(r"T=(\d+) n=(\d+) (\d+)us acc((?: \d+)+)", line):
            accs = [int(x) for x in m.group(4).split()]
            n = int(m.group(2)); agg[side][0] += n
            agg[side][1] += sum((i + 1) * c for i, c in enumerate(accs)); agg[side][2] += n * int(m.group(3))
    for m in re.findall(r"forced draft: rounds (\d+) forced tokens (\d+)", open(f, errors="replace").read()):
        agg[side][3] += int(m[0]); agg[side][4] += int(m[1])
for s in sorted(agg):
    r, t, us, fr, ft = agg[s]
    print(f"side {s}: rounds {r}, committed tokens {t}, tokens/round {t / r:.3f}, mean round {us / r:.0f} us, "
          f"tok/s by round time {t / us * 1e6:.1f}, forced rounds {fr} forced tokens {ft}")
