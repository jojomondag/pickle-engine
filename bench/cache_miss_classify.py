#!/usr/bin/env python3
# Classifies cache misses (>8K uncached and less cache than the previous prompt) in recorded pi sessions by what preceded them. Aggregates only.
import json, glob, os, collections, re, datetime
allturns = []
per = {}
for p in glob.glob(os.path.expanduser('~/.pi/agent/sessions/*/*.jsonl')):
    rows = []
    for l in open(p):
        try: rows.append(json.loads(l))
        except: pass
    per[p] = rows
    for i, r in enumerate(rows):
        m = r.get('message') or {}
        if m.get('role') == 'assistant' and m.get('provider') == 'pickleengine' and m.get('stopReason') != 'error':
            allturns.append((m.get('timestamp', 0), p, i))
allturns.sort()
cls = collections.Counter(); wall = collections.Counter(); ex = collections.defaultdict(list)
RESTART = re.compile(r'pickle-bench|pickle-release|basalt-serve|PICKLE_HOST=|desktop-night|qwengine-serve|ab-real|longqa|bench\.py|8090', re.I)
prev_by_sess = {}
for k, (t, p, i) in enumerate(allturns):
    rows = per[p]; m = rows[i]['message']; u = m.get('usage') or {}
    prevk = prev_by_sess.get(p); prev_by_sess[p] = k
    if prevk is None or u.get('input', 0) <= 8000: continue
    pt, pp, pi_ = allturns[prevk]; pu = per[pp][pi_]['message'].get('usage') or {}
    prev_prompt = pu.get('input', 0) + pu.get('cacheRead', 0)
    cache = u.get('cacheRead', 0)
    if cache >= prev_prompt - 1000: continue  # new content, not a miss
    between = rows[pi_ + 1:i]
    types = {x.get('type') for x in between}
    cmds = ' '.join(json.dumps(c.get('arguments')) for c in (per[pp][pi_]['message'].get('content') or []) if c.get('type') == 'toolCall')
    others = {allturns[j][1] for j in range(prevk + 1, k)} - {p}
    if 'compaction' in types: c = 'client compaction'
    elif 'context_edit' in types: c = 'client context_edit'
    elif cache == 0 and RESTART.search(cmds): c = 'own tool call restarted/borrowed the server (bench, release, serve)'
    elif cache == 0 and others: c = 'cache 0, another pi session ran in between'
    elif cache == 0: c = 'cache 0, unexplained (external restart / other client)'
    else: c = 'partial loss'
    cls[c] += 1; wall[c] += m.get('durationMs', 0) / 1000
    ex[c].append((datetime.datetime.fromtimestamp(t/1000).strftime('%d %H:%M'), prev_prompt, cache, cmds[:120]))
tot = sum(wall.values())
for c in cls: print(f"{c:70} n={cls[c]:3} wall={wall[c]:5.0f}s {wall[c]/tot:5.1%}")
for c in ex:
    print('==', c)
    for e in ex[c][:6]: print('  ', e)
