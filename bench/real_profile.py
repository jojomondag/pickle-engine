#!/usr/bin/env python3
# Wall-time profile of recorded Fast Friend turns (pi sessions, provider pickleengine): token mix, cache hits,
# and a least-squares split of durationMs into per-turn overhead + prefill + decode. Needs numpy. Aggregates only.
import json, glob, os, statistics as st, sys
import numpy as np
rows = []
for p in glob.glob(os.path.expanduser('~/.pi/agent/sessions/*/*.jsonl')):
    for l in open(p):
        try: r = json.loads(l)
        except: continue
        m = r.get('message') or {}
        if m.get('role') != 'assistant' or m.get('provider') != 'pickleengine' or not m.get('durationMs'): continue
        u = m.get('usage') or {}
        parts = m.get('content') or []
        think = sum(len(x.get('thinking', '')) for x in parts if x.get('type') == 'thinking')
        text = ''.join(x.get('text', '') for x in parts if x.get('type') == 'text')
        code = sum(len(b) for b in text.split('```')[1::2])
        tool = sum(len(json.dumps(x.get('arguments'))) for x in parts if x.get('type') == 'toolCall')
        ncalls = sum(1 for x in parts if x.get('type') == 'toolCall')
        rows.append(dict(ts=m.get('timestamp', 0), inp=u.get('input', 0), cache=u.get('cacheRead', 0), out=u.get('output', 0),
                         reas=u.get('reasoning', 0), dur=m['durationMs'] / 1000, think=think, prose=len(text) - code, code=code,
                         tool=tool, ncalls=ncalls, stop=m.get('stopReason')))
print("turns", len(rows))
def q(v): v = sorted(v); return f"med {v[len(v)//2]:.2f}  p90 {v[int(len(v)*.9)]:.2f}  mean {st.mean(v):.2f}"
for k in ['inp', 'cache', 'out', 'reas', 'dur']:
    print(f"{k:6}", q([r[k] for r in rows]))
unc = [r['inp'] for r in rows]
print("uncached", q(unc))
print("prompt", q([r["inp"]+r["cache"] for r in rows])); print("cache-hit share of prompt tokens", sum(r["cache"] for r in rows) / sum(r["inp"]+r["cache"] for r in rows))
print("turns with uncached > 2000:", sum(1 for x in unc if x > 2000) / len(rows), " > 8000:", sum(1 for x in unc if x > 8000) / len(rows))
print("turns with reasoning > 10 tok:", sum(1 for r in rows if r['reas'] > 10) / len(rows))
tot = {k: sum(r[k] for r in rows) for k in ['think', 'prose', 'code', 'tool']}
T = sum(tot.values()); print("output chars share:", {k: round(v / T, 3) for k, v in tot.items()})
print("stop reasons:", {s: sum(1 for r in rows if r['stop'] == s) for s in set(r['stop'] for r in rows)})
# regression dur = a + b*uncached + c*out
X = np.array([[1, r['inp'], r['out']] for r in rows], float); y = np.array([r['dur'] for r in rows])
ok = y < np.percentile(y, 99)
coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
a, b, c = coef
print(f"fit: overhead {a*1000:.0f} ms/turn, prefill {1/b if b>0 else float('inf'):.0f} tok/s, decode {1/c:.0f} tok/s (client-side, R2={1-((y[ok]-X[ok]@coef)**2).sum()/((y[ok]-y[ok].mean())**2).sum():.2f})")
pa, pb, pc = a * ok.sum(), (b * X[ok, 1]).sum(), (c * X[ok, 2]).sum()
s = pa + pb + pc
print(f"estimated wall split: overhead {pa/s:.1%}  prefill {pb/s:.1%}  decode {pc/s:.1%}  (total {y[ok].sum()/3600:.1f} h)")
# recent only
rec = [r for r in rows if r['ts'] > max(x['ts'] for x in rows) - 86400e3]
print("last 24h turns", len(rec), "dur", q([r['dur'] for r in rec]), "uncached", q([r['inp'] for r in rec]), "out", q([r['out'] for r in rec]))
O=sum(r['out'] for r in rows); R=sum(r['reas'] for r in rows)
print("reasoning share of output tokens", R/O)
big=[r for r in rows if r['inp']>8000]
print("miss turns", len(big), "uncached tokens in misses share", sum(r['inp'] for r in big)/sum(r['inp'] for r in rows), "their dur share", sum(r['dur'] for r in big)/sum(r['dur'] for r in rows))
print("tool-call turns share", sum(1 for r in rows if r['ncalls'])/len(rows), "turns with reasoning>10 dur share", sum(r['dur'] for r in rows if r['reas']>10)/sum(r['dur'] for r in rows))
print("total dur h", sum(r['dur'] for r in rows)/3600)
