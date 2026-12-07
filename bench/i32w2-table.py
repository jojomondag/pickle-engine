#!/usr/bin/env python3
"""i32-w2: mean/range per side of results/bench-<prefix><side><n>.json and % vs off."""
import json, glob, re, statistics, sys
prefix = sys.argv[1] if len(sys.argv) > 1 else "i32-w2-"
sides = sys.argv[2].split(",") if len(sys.argv) > 2 else ["off", "A", "B", "AB"]
keys = ["qa", "code", "svg", "codegen", "longcode", "chat", "prose", "prefill", "real", "real_chat", "real_code", "real_mixed"]
data = {}
for s in sides:
    runs = []
    for f in sorted(glob.glob(f"results/bench-{prefix}{s}[0-9]*.json")):
        if not re.fullmatch(rf"results/bench-{re.escape(prefix)}{s}\d+\.json", f): continue
        runs.append(json.load(open(f)).get("pickle", {}))
    data[s] = runs
print("| metric | " + " | ".join(f"{s} (n={len(data[s])}) mean [min, max] | {s} vs off" for s in sides) + " |")
print("|---" * (2 * len(sides) + 1) + "|")
for k in keys:
    cells = []
    base = [r[k] for r in data.get("off", []) if isinstance(r.get(k), (int, float))]
    bm = statistics.mean(base) if base else None
    for s in sides:
        v = [r[k] for r in data[s] if isinstance(r.get(k), (int, float))]
        if not v: cells += ["-", "-"]; continue
        m = statistics.mean(v)
        cells.append(f"{m:.1f} [{min(v):g}, {max(v):g}]")
        cells.append(f"{100*(m/bm-1):+.2f} %" if bm and s != "off" else "")
    print(f"| {k} | " + " | ".join(cells) + " |")
