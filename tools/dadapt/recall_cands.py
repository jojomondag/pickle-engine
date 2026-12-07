#!/usr/bin/env python3
"""Iteration 33 W2: recompute the DFlash draft distribution beyond the dumped top-16, per slot, on CPU.
usage: recall_cands.py <lab.npz> <trace.jsonl> <out.npz> [--model-dir DIR] [--K 128] [--threads 16]
The engine's DFlash candidates are the top-16 LM logits (h @ lm_head^T) over the draft domain = the 32,768-row
draft vocabulary (BPE ids 0..32735 + specials 248044..248075) UNION the per-sequence supplement (the 512 most
recently first-seen out-of-vocabulary tokens of the sequence, FIFO ring; runtime.cpp note_dflash_tokens).
This script simulates the supplement exactly from the trace (ctx + generated tokens of each request), recomputes
the logits from the dumped final normalized hidden states h (bf16 lm_head of the served checkpoint; the engine
uses its fp8 copy) and writes per slot: top-K domain candidate ids/logits, the true token's domain rank
(0-based; -1 = outside the domain), its logit, and its full-vocabulary rank when outside the domain.
PRIVATE: per-token output derived from the user's turns. Keep it in ~/scratch."""
import argparse, json, os, time
import numpy as np, torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("lab"); ap.add_argument("trace"); ap.add_argument("out")
ap.add_argument("--model-dir", default=os.path.expanduser("~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"))
ap.add_argument("--K", type=int, default=128); ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--vocab", type=int, default=32768, help="draft vocabulary rows (32768 = served, 49152 = the engine's other option, 0 = full vocabulary, no supplement)")
a = ap.parse_args()
torch.set_num_threads(a.threads)
V = 248320; SB, SC, NSUPP = 248044, 32, 512
D0 = np.concatenate([np.arange(a.vocab - SC), np.arange(SB, SB + SC)]) if a.vocab else np.arange(V)
if not a.vocab:
    NSUPP = 0
invocab = np.zeros(V, bool); invocab[D0] = True

t0 = time.time()
f = safe_open(os.path.join(a.model_dir, "model-00003-of-00003.safetensors"), "pt")
W = f.get_tensor("lm_head.weight")                      # bf16 [V, 2048]
W0 = W[torch.from_numpy(D0)].float()                    # [32768, 2048]
print(f"lm_head loaded {time.time() - t0:.1f}s", flush=True)

z = np.load(a.lab)
d = {k: z[k] for k in ["h", "cid", "cval", "y", "slot", "turn", "F"]}
N = len(d["y"])
# trace requests (dump turn t == trace request t, incl. warmup, as real_label.py)
reqs = []
for line in open(a.trace):
    r = json.loads(line)
    if "ctx" in r:
        cur = {"ctx": r["ctx"], "gen": []}; reqs.append(cur)
    elif "end" in r:
        cur = None
    elif cur is not None:
        cur["gen"] += r["t"]
print(f"{N} slots, {len(reqs)} trace requests ({time.time() - t0:.1f}s)", flush=True)

top_id = np.zeros((N, a.K), np.int32); top_l = np.zeros((N, a.K), np.float32)
yrank = np.full(N, -1, np.int32); ylog = np.zeros(N, np.float32); yfull = np.full(N, -1, np.int32)
suppn = np.zeros(N, np.int16)
turns = np.unique(d["turn"])
done = 0
for t in turns:
    idx = np.where(d["turn"] == t)[0]
    rq = reqs[int(t)]
    seq = np.array(rq["ctx"] + rq["gen"], np.int64)
    # exact supplement ring over seq in order; snapshot after seq[:F+1] for each block anchor F
    oov_pos = np.where(~invocab[np.clip(seq, 0, V - 1)])[0]
    Fs = np.unique(d["F"][idx]); snaps = {}
    ring = []; wp = 0; inset = set(); oi = 0
    for F in Fs:
        while oi < len(oov_pos) and oov_pos[oi] <= F:
            tok = int(seq[oov_pos[oi]]); oi += 1
            if tok in inset:
                continue
            if NSUPP == 0:
                continue
            if len(ring) < NSUPP:
                ring.append(tok)
            else:
                inset.discard(ring[wp]); ring[wp] = tok; wp = (wp + 1) % NSUPP
            inset.add(tok)
        snaps[int(F)] = frozenset(inset)
    union = sorted(set().union(*snaps.values())) if snaps else []
    h = torch.from_numpy(d["h"][idx].astype(np.int16)).view(torch.bfloat16).float()
    L0 = h @ W0.T                                                    # [n, 32768]
    if union:
        U = torch.tensor(union, dtype=torch.long)
        Ls = h @ W[U].float().T                                      # [n, |U|]
        mem = torch.zeros(len(idx), len(union), dtype=torch.bool)
        pos = {tok: j for j, tok in enumerate(union)}
        for r, i in enumerate(idx):
            s = snaps[int(d["F"][i])]
            mem[r, [pos[x] for x in s]] = True
        Ls = Ls.masked_fill(~mem, float("-inf"))
        Lall = torch.cat([L0, Ls], 1); ids_all = torch.cat([torch.from_numpy(D0).long(), U])
    else:
        Lall = L0; ids_all = torch.from_numpy(D0).long(); mem = None
    tv, ti = Lall.topk(a.K, 1)
    top_id[idx] = ids_all[ti].numpy(); top_l[idx] = tv.numpy()
    y = torch.from_numpy(d["y"][idx])
    yl = (h * W[y].float()).sum(-1)                                  # logit of the true token
    ylog[idx] = yl.numpy()
    ind = torch.from_numpy(invocab[d["y"][idx]])
    if union:
        insup = torch.tensor([int(d["y"][i]) in snaps[int(d["F"][i])] for i in idx])
        ind = ind | insup
    rk = (Lall > yl[:, None]).sum(1)
    yrank[idx] = torch.where(ind, rk, torch.full_like(rk, -1)).numpy()
    suppn[idx] = [len(snaps[int(d["F"][i])]) for i in idx]
    out_dom = np.where(~ind.numpy())[0]
    if len(out_dom):   # full-vocabulary rank of tokens the domain cannot hold
        Lf = torch.cat([h[out_dom] @ W[c:c + 32768].float().T for c in range(0, V, 32768)], 1)
        yfull[idx[out_dom]] = (Lf > yl[out_dom][:, None]).sum(1).numpy()
    done += len(idx)
    if int(t) % 20 == 0:
        print(f"turn {t}: {done}/{N} slots ({time.time() - t0:.0f}s)", flush=True)
# validation against the engine's dumped top-16 (fp8 head): set overlap and recall agreement
ov = np.mean([len(set(top_id[i, :16]) & set(d["cid"][i])) / 16 for i in range(0, N, 7)])
r16_dump = np.mean([d["y"][i] in d["cid"][i] for i in range(N)])
r16_mine = np.mean((yrank >= 0) & (yrank < 16))
print(f"validation: mean top-16 set overlap with dump {ov:.4f}; recall@16 dump {r16_dump:.4f} recomputed {r16_mine:.4f}; "
      f"y outside domain {np.mean(yrank < 0):.4f}; mean supplement size {suppn.mean():.0f}")
np.savez(a.out, top_id=top_id, top_l=top_l, yrank=yrank, ylog=ylog, yfull=yfull, suppn=suppn)
print(f"done {time.time() - t0:.0f}s")
