# usage: for i in 0..7: python features.py i 8 OUTDIR (needs `tokenizers`); then python grid.py OUTDIR
# Per-position repeat features of recorded thinking for the DRY trade-off grid (sup4, lever 5).
import sys, os, json, glob, pickle, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from loop_guard_corpus import thinking_trip
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.expanduser("~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe/tokenizer-compat/tokenizer.json"))
shard, nshard = int(sys.argv[1]), int(sys.argv[2])
cache = {}
def tech(t):
    if t not in cache:
        s = tok.decode([t]).strip()
        cache[t] = (not s) or any(c.isdigit() for c in s) or not any(c.isalpha() for c in s) or '_' in s or any(c in s for c in '()[]{}<>=/\\`$#@*|;:.,"\'')
    return cache[t]
out = []
k = -1
for path in sorted(glob.glob(os.path.expanduser("~/.pi/agent/sessions/*/*.jsonl"))):
    for line in open(path):
        try: row = json.loads(line)
        except: continue
        m = row.get("message") or {}
        if m.get("role") != "assistant" or not isinstance(m.get("content"), list) or m.get("provider") not in ("pickleengine", "qwengine"): continue
        th = "".join(p.get("thinking", "") for p in m["content"] if p.get("type") == "thinking")
        if not th: continue
        k += 1
        if k % nshard != shard: continue
        trip = thinking_trip(th)
        enc = tok.encode(th, add_special_tokens=False); ids, offs = enc.ids, enc.offsets
        trip_tok = None if trip is None else next((q for q, (s, e) in enumerate(offs) if e > trip), len(ids))
        n = len(ids) if trip_tok is None else trip_tok
        # code-span state per char: inside ``` block or inline `...` on the line
        incode = []
        fence = False; inline = False; i = 0
        flags = bytearray(len(th) + 1)
        while i < len(th):
            if th.startswith("```", i): fence = not fence; inline = False; flags[i:i+3] = b'\1\1\1'; i += 3; continue
            c = th[i]
            if c == '\n': inline = False
            elif c == '`' and not fence: inline = not inline
            flags[i] = 1 if (fence or inline or c == '`') else 0
            i += 1
        pairs = {}; feats = []
        for p in range(1, n):
            if p >= 2: pairs.setdefault((ids[p-2], ids[p-1]), []).append(p-2)
            ms = []
            for i0 in pairs.get((ids[p-1], ids[p]), ()):
                d = p - 1 - i0
                if d > 2048: continue
                mm = 1
                while mm < 64 and i0 - mm >= 0 and ids[i0-mm] == ids[p-1-mm]: mm += 1
                if mm >= 4: ms.append((mm, d))
            if ms:
                feats.append((p, tuple(ms), tech(ids[p]), flags[offs[p][0]] if offs[p][0] < len(flags) else 0))
        out.append((trip_tok is not None, n, trip_tok, feats))
pickle.dump(out, open(os.path.join(sys.argv[3], f"feat{shard}.pkl"), "wb"))
