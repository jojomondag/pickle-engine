#!/usr/bin/env python3
"""Iteration 33 W2: DFlash candidate recall at k and the ESTIMATED tokens/round of a wider candidate set.
usage: recall_eval.py <lab.npz> <cands.npz> [--sess list] [--json out.json] [--boot 1000]
lab.npz from real_label.py (W5), cands.npz from recall_cands.py. Everything here is held out (no fitting).
Selector score of candidate c at slot i (dflash_select_candidates_kernel, teacher-forced pred as W5's train.py):
    s_c = lm_logit_c + <pred_cb[pred] * (W_g h_i), succ_cb[c]>,   q = softmax(s / 0.7) over the k candidates,
candidates = the top-k LM logits over the draft domain (draft vocab + supplement). Per-slot acceptance
alpha_k = sum_c min(p_c, q_c) (p = the target's filtered distribution); ceiling alpha*_k = p(top-k set).
Tokens/round: W5's qrounds method (DFlash rounds of the real replay add (tf accepted at k) - (tf accepted at 16),
truncated at the round's width; lookup rounds keep their measured tokens; widths and lookup choice unchanged)."""
import argparse, json, os
import numpy as np, torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("lab"); ap.add_argument("cands"); ap.add_argument("--sess", default="")
ap.add_argument("--json", default="")
ap.add_argument("--ref-cands", default="", help="cands.npz of the served domain: also report k=16 here vs k=16 there (draft-vocab lever)"); ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--ckpt", default=os.path.expanduser("~/Work/basalt-test/ckpt/Qwen4-35B-A3B-Dflash2/model.safetensors"))
ap.add_argument("--tdraft", type=float, default=0.7); ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(a.threads)
KS = [1, 2, 4, 8, 16, 32, 64, 128]; KW = [16, 32, 64, 128]
CLSN = ["xml", "name", "copy", "arg", "prose", "think", "think_end", "eot", "none", "nodraft"]
GROUP = {"structure": ["xml", "name"], "copy": ["copy"], "arg": ["arg"], "think": ["think", "think_end"],
         "prose": ["prose"], "eot": ["eot"]}
z = np.load(a.lab); c = np.load(a.cands)
d = {k: z[k] for k in ["h", "cid", "cval", "pred", "y", "pid", "pp", "slot", "turn", "F", "cls", "sess"]}
d.update({k: c[k] for k in ["top_id", "top_l", "yrank", "yfull"]})
if a.ref_cands:
    rc_ = np.load(a.ref_cands); d["ref_id"] = rc_["top_id"][:, :16]; d["ref_l"] = rc_["top_l"][:, :16]
Q = {k: z[k] for k in z.files if k.startswith("q_")}
keep = d["sess"] >= 0
if a.sess:
    keep &= np.isin(d["sess"], [int(x) for x in a.sess.split(",")])
d = {k: v[keep] for k, v in d.items()}
qk = Q["q_sess"] >= 0
if a.sess:
    qk &= np.isin(Q["q_sess"], [int(x) for x in a.sess.split(",")])
Q = {k: v[qk] for k, v in Q.items()}
N = len(d["y"]); print(f"{N} slots, {len(Q['q_n'])} rounds")

f = safe_open(a.ckpt, "pt")
Wg = f.get_tensor("candidate_selector.hidden_projection.weight").float()
pred_cb = f.get_tensor("candidate_selector.predecessor_codebook"); succ_cb = f.get_tensor("candidate_selector.successor_codebook")


def p_at(ids):
    """target p at each candidate id [N, k]."""
    out = np.zeros(ids.shape, np.float32)
    for j in range(d["pid"].shape[1]):
        out += (ids == d["pid"][:, j:j + 1]) * d["pp"][:, j:j + 1]
    return out


alpha = {}; alpha_star = {}
CH = 16384
for k in ["dump", "ref"] + KW:
    alpha[k] = np.zeros(N, np.float32)
for s0 in range(0, N, CH):
    sl = slice(s0, min(N, s0 + CH))
    h = torch.from_numpy(d["h"][sl].astype(np.int16)).view(torch.bfloat16).float()
    pg = pred_cb[torch.from_numpy(d["pred"][sl])].float() * (h @ Wg.T)                 # [n, 256]
    for nm, ids, lg in [("dump", d["cid"][sl], d["cval"][sl]), ("wide", d["top_id"][sl], d["top_l"][sl])] + \
            ([("ref", d["ref_id"][sl], d["ref_l"][sl])] if a.ref_cands else []):
        ids_t = torch.from_numpy(ids.astype(np.int64))
        sc = torch.from_numpy(lg) + torch.einsum("nr,ncr->nc", pg, succ_cb[ids_t].float())
        pc = torch.zeros(ids.shape)
        pid = torch.from_numpy(d["pid"][sl].astype(np.int64)); pp = torch.from_numpy(d["pp"][sl])
        for j in range(pid.shape[1]):
            pc += (ids_t == pid[:, j:j + 1]).float() * pp[:, j:j + 1]
        if nm in ("dump", "ref"):
            q = torch.softmax(sc / a.tdraft, -1); alpha[nm][sl] = torch.minimum(q, pc).sum(-1).numpy()
        else:
            for k in KW:
                q = torch.softmax(sc[:, :k] / a.tdraft, -1)
                alpha[k][sl] = torch.minimum(q, pc[:, :k]).sum(-1).numpy()
                alpha_star.setdefault(k, np.zeros(N, np.float32))[sl] = pc[:, :k].sum(-1).numpy()
print("mean per-slot alpha: dump16 %.4f | " % alpha["dump"].mean() + " | ".join(f"k{k} {alpha[k].mean():.4f} (ceiling {alpha_star[k].mean():.4f})" for k in KW))

yr = d["yrank"]; cls = d["cls"]; slot = d["slot"]
print("per-position alpha k16: " + " ".join(f"{i + 1}:{alpha[16][slot == i].mean():.4f}" for i in range(7)))
R = {}


def recall_row(mask):
    return {k: float(np.mean((yr[mask] >= 0) & (yr[mask] < k))) for k in KS} | {"absent": float(np.mean(yr[mask] < 0)), "n": int(mask.sum())}


R["slot_all"] = recall_row(np.ones(N, bool))
R["slot_class"] = {g: recall_row(np.isin(cls, [CLSN.index(x) for x in nm])) for g, nm in GROUP.items()}
R["slot_pos"] = {int(i) + 1: recall_row(slot == i) for i in range(7)}
argm = cls == CLSN.index("arg")
R["arg_pos"] = {int(i) + 1: recall_row(argm & (slot == i)) for i in range(7)}

# first rejected slot of every DFlash round of the replay (class = q_cls)
key = {}
for i in range(N):
    key[(int(d["turn"][i]), int(d["F"][i]), int(d["slot"][i]))] = i
fr = []; frc = []
for t, p0, k, aa, src, qc in zip(Q["q_turn"], Q["q_p0"], Q["q_k"], Q["q_a"], Q["q_src"], Q["q_cls"]):
    if src in ("M", "N") and k > 0 and aa < k:
        i = key.get((int(t), int(p0), int(aa)))
        if i is not None:
            fr.append(i); frc.append(int(qc))
fr = np.array(fr); frc = np.array(frc)
print(f"first-rejection slots matched: {len(fr)}")
R["firstrej_class"] = {}
for g, nm in GROUP.items():
    m = np.zeros(N, bool); m[fr[np.isin(frc, [CLSN.index(x) for x in nm])]] = True
    if m.any():
        R["firstrej_class"][g] = recall_row(m)
R["firstrej_all"] = (lambda m: (m.__setitem__(fr, True), recall_row(m))[1])(np.zeros(N, bool))
# rank histogram (1-based rank in the draft domain), free-argument first rejections and all free-argument slots
BINS = [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 1024), (1025, 10 ** 9)]


def hist(ix):
    r = yr[ix] + 1
    out = {f"{lo}-{hi}" if hi < 10 ** 9 else f">{lo - 1}": float(np.mean((r >= lo) & (r <= hi))) for lo, hi in BINS}
    out["outside draft domain"] = float(np.mean(yr[ix] < 0))
    yf = d["yfull"][ix][yr[ix] < 0]
    out["outside: full-vocab rank <=64"] = float(np.mean(yf < 64)) if len(yf) else 0.0
    out["n"] = int(len(ix)); return out


arg_fr = fr[frc == CLSN.index("arg")]
R["hist_arg_firstrej"] = hist(arg_fr)
R["hist_arg_slots"] = hist(np.where(argm)[0])
R["hist_arg_firstrej_slot0"] = hist(arg_fr[slot[arg_fr] == 0])

# tokens/round estimate (W5 qrounds) per k, relative to the recomputed k=16 and with the dump's stock as base
turn_of = []; n = Q["q_n"].astype(float); G = {k: np.zeros(len(n)) for k in ["dump", "ref"] + KW}; GS = {k: np.zeros(len(n)) for k in KW}
miss = 0
for r, (t, p0, k, src) in enumerate(zip(Q["q_turn"], Q["q_p0"], Q["q_k"], Q["q_src"])):
    if not (src in ("M", "N") and k > 0):
        continue
    ix = [key.get((int(t), int(p0), j)) for j in range(min(int(k), 7))]
    if ix[0] is None:
        miss += 1; continue
    for kk in G:
        pr = 1.0; s = 0.0
        for i in ix:
            if i is None:
                break
            pr *= alpha[kk][i]; s += pr
        G[kk][r] = s
    for kk in KW:
        pr = 1.0; s = 0.0
        for i in ix:
            if i is None:
                break
            pr *= alpha_star[kk][i]; s += pr
        GS[kk][r] = s
turns = Q["q_turn"]; ut, tix = np.unique(turns, return_inverse=True)


def boot(new, old):
    a1 = np.bincount(tix, new, len(ut)); a0 = np.bincount(tix, old, len(ut))
    v = a1.sum() / a0.sum() - 1; rng = np.random.default_rng(0); rel = []
    for _ in range(a.boot):
        rr = rng.integers(0, len(ut), len(ut)); rel.append(a1[rr].sum() / a0[rr].sum() - 1)
    lo, hi = np.percentile(rel, [2.5, 97.5]); return float(v), [float(lo), float(hi)]


base = n.sum() / len(n)
print(f"rounds {len(n)}, DFlash rounds without a block {miss}; measured {base:.3f} tok/round; "
      f"tf accepted/DFlash round: dump16 {G['dump'][np.isin(Q['q_src'], ['M', 'N'])].mean():.3f} recomputed16 {G[16][np.isin(Q['q_src'], ['M', 'N'])].mean():.3f}")
R["tokens_per_round"] = {"measured": base, "rounds": int(len(n)), "n_sum": float(n.sum()), "G16_sum": float(G[16].sum()), "GS16_sum": float(GS[16].sum())}
for kk in KW[1:]:
    v, ci = boot(n + G[kk] - G[16], n)
    vs, cis = boot(n + GS[kk] - GS[16], n)
    R["tokens_per_round"][f"k{kk}"] = dict(est=float((n + G[kk] - G[16]).sum() / len(n)), rel=v, ci=ci,
                                           ceiling_perfect_selector_rel=vs, ceiling_ci=cis)
    print(f"k={kk}: ESTIMATED tok/round {(n + G[kk] - G[16]).sum() / len(n):.3f} ({100 * v:+.2f} % [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]); "
          f"perfect-selector widening ceiling (alpha = p mass of the set, k vs 16) {100 * vs:+.2f} % [{100 * cis[0]:+.2f}, {100 * cis[1]:+.2f}]")
if a.ref_cands:
    for kk in KW:
        v, ci = boot(n + G[kk] - G["ref"], n)
        R["tokens_per_round"][f"vs_ref16_k{kk}"] = dict(rel=v, ci=ci)
        print(f"this domain at k={kk} vs the reference domain at k=16 (stock selector): {100 * v:+.2f} % [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]")
vs, cis = boot(n + GS[16] - G[16], n)
R["tokens_per_round"]["k16_perfect_selector_rel"] = vs
print(f"k=16 perfect selector (q = p on the 16): {100 * vs:+.2f} % [{100 * cis[0]:+.2f}, {100 * cis[1]:+.2f}]")
# gain by first-rejection class of the round (tokens/round contributed), k=32/64
R["gain_by_round_class"] = {}
for kk in KW[1:3]:
    R["gain_by_round_class"][kk] = {g: float((G[kk] - G[16])[np.isin(Q["q_cls"], [CLSN.index(x) for x in nm])].sum() / len(n))
                                    for g, nm in list(GROUP.items()) + [("none", ["none"])]}
print(json.dumps({k: R[k] for k in ["slot_all", "slot_class", "firstrej_class", "hist_arg_firstrej", "gain_by_round_class"]}, indent=None))
if a.json:
    json.dump(R, open(a.json, "w"), indent=1)
