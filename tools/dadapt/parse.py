#!/usr/bin/env python3
"""Parse a PICKLE_DADAPT_DUMP file into teacher-forced per-slot arrays (.npz).
usage: parse.py <dump.bin> <out.npz>
Per slot i of a block with anchor position F: target position F+1+i, pred = token at F+i (slot 0: anchor),
y = emitted token at F+1+i, p = the target's filtered distribution at that position (row that emitted it).
Slots whose target position has no p (turn end, first token) are dropped; a block keeps its leading slots."""
import sys, struct
import numpy as np

S, K, H, C = 7, 16, 2048, 20
buf = open(sys.argv[1], "rb").read()
off = 0; turn = -1
blocks = []          # (turn, F, anchor, drafts, ids, vals, h)
pos_tok = {}         # (turn, pos) -> token
pos_p = {}           # (turn, pos) -> (ids[20], probs[20])
bad_support = 0; n_rows = 0
rounds = []          # VRF2 only: per verify round turn, anchor position, width, draft kind, accepted
while off < len(buf):
    magic, = struct.unpack_from("<i", buf, off)
    if magic == 0x31545346:   # FST1
        _, pos, tok = struct.unpack_from("<3i", buf, off); off += 12
        turn += 1; pos_tok[(turn, pos)] = tok
    elif magic == 0x314B4244:  # DBK1
        _, F, anchor = struct.unpack_from("<3i", buf, off); off += 12
        drafts = np.frombuffer(buf, np.int32, S, off); off += 4 * S
        ids = np.frombuffer(buf, np.int32, S * K, off).reshape(S, K); off += 4 * S * K
        vals = np.frombuffer(buf, np.float32, S * K, off).reshape(S, K); off += 4 * S * K
        h = np.frombuffer(buf, np.uint16, S * H, off).reshape(S, H); off += 2 * S * H
        blocks.append((turn, F, anchor, drafts, ids, vals, h))
    elif magic in (0x31465256, 0x32465256):  # VRF1 / VRF2
        if magic == 0x31465256:
            _, T, p0, n = struct.unpack_from("<4i", buf, off); off += 16
        else:
            _, T, p0, n, kk, kind, acc = struct.unpack_from("<7i", buf, off); off += 28
            vdr = np.frombuffer(buf, np.int32, kk, off).copy(); off += 4 * kk
            rounds.append(dict(turn=turn, p0=p0, k=kk, kind=kind, acc=acc, drafts=vdr))
        lic = np.frombuffer(buf, np.int32, n, off); off += 4 * n
        for j in range(n):
            sup, = struct.unpack_from("<i", buf, off); off += 4
            pid = np.frombuffer(buf, np.int32, C, off); off += 4 * C
            pp = np.frombuffer(buf, np.float32, C, off).copy(); off += 4 * C
            pp[sup:] = 0.0; pid = pid.copy(); pid[sup:] = -1
            pos = p0 + 1 + j
            pos_tok[(turn, pos)] = int(lic[j]); pos_p[(turn, pos)] = (pid, pp)
            n_rows += 1
            if int(lic[j]) not in pid[:sup]:
                bad_support += 1
    else:
        raise SystemExit(f"bad magic {magic:#x} at {off}")
print(f"turns {turn + 1} blocks {len(blocks)} p-rows {n_rows} emitted-token-not-in-support {bad_support}")

# intool: the anchor lies inside an emitted <tool_call> ... </tool_call> (the engine can track this from
# the committed tokens; a per-request gate for a tool-call-specific head).
TC_OPEN, TC_CLOSE = 248058, 248059
state = {}   # (turn, pos) -> inside tool call after this token
for (t, pos) in sorted(pos_tok):
    prev = state.get((t, pos - 1), False)
    tok = pos_tok[(t, pos)]
    state[(t, pos)] = True if tok == TC_OPEN else (False if tok == TC_CLOSE else prev)
cols = {k: [] for k in ["h", "cid", "cval", "pred", "y", "pid", "pp", "slot", "turn", "block", "edraft", "intool", "F"]}
nb = 0
for bi, (t, F, anchor, drafts, ids, vals, h) in enumerate(blocks):
    prev = anchor; kept = 0
    if pos_tok.get((t, F), anchor) != anchor:
        continue  # anchor mismatch: skip (should not happen)
    for i in range(S):
        key = (t, F + 1 + i)
        if key not in pos_p:
            break
        pid, pp = pos_p[key]
        cols["h"].append(h[i]); cols["cid"].append(ids[i]); cols["cval"].append(vals[i])
        cols["pred"].append(prev); cols["y"].append(pos_tok[key]); cols["pid"].append(pid); cols["pp"].append(pp)
        cols["slot"].append(i); cols["turn"].append(t); cols["block"].append(nb); cols["edraft"].append(drafts[i])
        cols["intool"].append(state.get((t, F), False)); cols["F"].append(F)
        prev = pos_tok[key]; kept += 1
    if kept:
        nb += 1
out = {k: np.array(v) for k, v in cols.items()}
if rounds:
    # map each verify round to the slots of the DFlash block anchored at its anchor position
    out["r_turn"] = np.array([r["turn"] for r in rounds]); out["r_p0"] = np.array([r["p0"] for r in rounds])
    out["r_k"] = np.array([r["k"] for r in rounds]); out["r_kind"] = np.array([r["kind"] for r in rounds])
    out["r_acc"] = np.array([r["acc"] for r in rounds])
    print(f"rounds {len(rounds)} dflash-kind {np.mean(out['r_kind']):.3f} mean k {np.mean(out['r_k']):.2f} mean acc {np.mean(out['r_acc']):.3f}")
np.savez(sys.argv[2], **out)
print(f"intool frac {out['intool'].mean():.3f}")
print(f"slots {len(out['y'])} blocks {nb} y-in-candidates {np.mean([y in c for y, c in zip(out['y'], out['cid'])]):.3f}")
