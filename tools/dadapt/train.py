#!/usr/bin/env python3
"""Offline head-only adaptation of the DFlash2 candidate selector on teacher-forced dumps, and evaluation.
usage: train.py --train a.npz[:turns] ... --test b.npz[:turns] ... [--steps N] [--loss ce|kl|tv] [--mode ...]
Draft score of candidate c at slot i (as dflash_select_candidates_kernel):
    s_c = a_i * lm_logit_c + b_i * <pred_cb[pred] * (W_g h_i + ...), succ_cb[c]> + <A h_i, succ_cb[c]>
stock: a=b=1, W_g = checkpoint, A = 0. q = softmax(s / T_draft) over the 16 candidates (T_draft = 0.7).
modes: scalar (a_i, b_i only), head (W_g + A + scalars), head_cb (+ codebook rows of seen tokens).
Metrics on test turns: top-1 agreement, greedy accepted drafts per block (leading argmax == emitted token),
spec-sampling expected accepted drafts per block (sum_k prod_{i<=k} sum_c min(p_c, q_c)), bootstrap CI over turns."""
import argparse, json, sys, time
import numpy as np, torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--test", nargs="+", required=True)
ap.add_argument("--val-frac", type=float, default=0.2)
ap.add_argument("--steps", type=int, default=600); ap.add_argument("--bs", type=int, default=4096)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--slr", type=float, default=1e-2)
ap.add_argument("--loss", default="kl", choices=["ce", "kl", "tv"])
ap.add_argument("--mode", default="head", choices=["scalar", "head", "head_cb"])
ap.add_argument("--tdraft", type=float, default=0.7); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--ckpt", default="/home/josef/Work/basalt-test/ckpt/Qwen4-35B-A3B-Dflash2/model.safetensors")
ap.add_argument("--save", default="")
ap.add_argument("--drop-test-turns", default="", help="comma list of test turn ids to drop (sensitivity)")
ap.add_argument("--rounds", action="store_true", help="engine-level estimate on the test file's VRF2 rounds")
ap.add_argument("--gate", action="store_true", help="train on and apply the tuned head only to slots inside a tool call")
ap.add_argument("--examples", default="", help="tokenizer.json: print the most common tokens fixed by tuning")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() and not __import__("os").environ.get("DADAPT_CPU") else "cpu"
torch.manual_seed(0)

def load(specs, tag):
    parts = []
    for si, spec in enumerate(specs):
        path, _, sel = spec.partition(":")
        d = {k: v for k, v in np.load(path).items() if not k.startswith("r_")}
        if sel:   # turn range lo-hi (inclusive lo, exclusive hi); mN:lo-hi selects turn % N in [lo, hi)
            tv = d["turn"]
            if sel.startswith("m"):
                mod, _, sel = sel[1:].partition(":"); tv = tv % int(mod)
            lo, hi = (int(x) for x in sel.split("-"))
            m = (tv >= lo) & (tv < hi)
            d = {k: v[m] for k, v in d.items()}
        d["turn"] = d["turn"].astype(np.int64) + 100000 * si
        d["block"] = d["block"].astype(np.int64) + 10_000_000 * si
        parts.append(d)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print(f"{tag}: {len(d['y'])} slots, {len(np.unique(d['block']))} blocks, {len(np.unique(d['turn']))} turns", flush=True)
    return d

def to_dev(d):
    h = torch.from_numpy(d["h"].astype(np.int16)).to(dev).view(torch.bfloat16).float()
    cid = torch.from_numpy(d["cid"].astype(np.int64)).to(dev)
    pid = torch.from_numpy(d["pid"].astype(np.int64)).to(dev)
    pp = torch.from_numpy(d["pp"]).to(dev)
    # p at each candidate (0 if outside the target's filtered support)
    pc = ((cid[:, :, None] == pid[:, None, :]).float() * pp[:, None, :]).sum(-1)
    y = torch.from_numpy(d["y"].astype(np.int64)).to(dev)
    return dict(h=h, cid=cid, cval=torch.from_numpy(d["cval"]).to(dev), pred=torch.from_numpy(d["pred"].astype(np.int64)).to(dev),
                y=y, ycand=(cid == y[:, None]), intool=torch.from_numpy(d["intool"].astype(bool)).to(dev), pc=pc, slot=torch.from_numpy(d["slot"].astype(np.int64)).to(dev),
                turn=d["turn"], block=d["block"], slot_np=d["slot"])

f = safe_open(a.ckpt, "pt")
Wg0 = f.get_tensor("candidate_selector.hidden_projection.weight").float().to(dev)      # [256, 2048]
pred_cb = f.get_tensor("candidate_selector.predecessor_codebook").to(dev)               # bf16 [V, 256]
succ_cb = f.get_tensor("candidate_selector.successor_codebook").to(dev)

def self_stock(B):
    g = B["h"] @ Wg0.T
    return B["cval"] + torch.einsum("nr,ncr->nc", pred_cb[B["pred"]].float() * g, succ_cb[B["cid"]].float())

class Head(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.a = torch.nn.Parameter(torch.ones(7, device=dev)); s.b = torch.nn.Parameter(torch.ones(7, device=dev))
        s.dWg = torch.nn.Parameter(torch.zeros_like(Wg0)); s.A = torch.nn.Parameter(torch.zeros_like(Wg0))
        s.dpred = None; s.dsucc = None
    def scores(s, B, stock=False):
        g = B["h"] @ (Wg0 if stock else Wg0 + s.dWg).T                        # [N, 256]
        pe = pred_cb[B["pred"]].float(); se = succ_cb[B["cid"]].float()         # [N,256], [N,16,256]
        if not stock and s.dpred is not None:
            pe = pe + s.dpred(B["pred"]); se = se + s.dsucc(B["cid"])
        dot = torch.einsum("nr,ncr->nc", pe * g, se)
        if stock:
            return B["cval"] + dot
        extra = torch.einsum("nr,ncr->nc", B["h"] @ s.A.T, se)
        tuned = s.a[B["slot"]][:, None] * B["cval"] + s.b[B["slot"]][:, None] * dot + extra
        if a.gate:
            return torch.where(B["intool"][:, None], tuned, self_stock(B))
        return tuned

def metrics(B, sc):
    q = torch.softmax(sc / a.tdraft, -1)
    alpha = torch.minimum(q, B["pc"]).sum(-1).cpu().numpy()
    top1 = (B["cid"].gather(1, sc.argmax(-1, keepdim=True))[:, 0] == B["y"]).float().cpu().numpy()
    return alpha, top1

def per_block(B, x):
    """expected accepted drafts per block: sum_k prod_{i<=k} x_i over the block's leading slots."""
    blk = B["block"]; out = {}; turn_of = {}
    order = np.lexsort((B["slot_np"], blk))
    cur = None; acc = 0.0; prod = 1.0
    for idx in order:
        b = blk[idx]
        if b != cur:
            if cur is not None: out[cur] = acc
            cur = b; acc = 0.0; prod = 1.0; turn_of[b] = B["turn"][idx]
        prod *= x[idx]; acc += prod
    out[cur] = acc
    bl = np.array(list(out)); return np.array([out[b] for b in bl]), np.array([turn_of[b] for b in bl])

def report(name, B, sc_stock, sc_tuned, boot=a.boot):
    res = {}
    al0, t10 = metrics(B, sc_stock); al1, t11 = metrics(B, sc_tuned)
    for key, x0, x1 in [("top1", t10, t11), ("greedy_acc", t10, t11), ("spec_acc", al0, al1)]:
        if key == "top1":
            v0, v1, turns = x0, x1, B["turn"]
        else:
            v0, turns = per_block(B, x0); v1, _ = per_block(B, x1)
        ut = np.unique(turns); idx = {t: np.where(turns == t)[0] for t in ut}
        s0 = np.array([v0[idx[t]].sum() for t in ut]); s1 = np.array([v1[idx[t]].sum() for t in ut]); n = np.array([len(idx[t]) for t in ut])
        rng = np.random.default_rng(0); rel = []
        for _ in range(boot):
            r = rng.integers(0, len(ut), len(ut))
            rel.append(s1[r].sum() / s0[r].sum() - 1)
        lo, hi = np.percentile(rel, [2.5, 97.5])
        res[key] = dict(stock=round(float(s0.sum() / n.sum()), 4), tuned=round(float(s1.sum() / n.sum()), 4),
                        rel=round(float(s1.sum() / s0.sum() - 1), 4), ci=[round(float(lo), 4), round(float(hi), 4)])
    print(f"[{name}] " + " | ".join(f"{k}: {v['stock']:.4f} -> {v['tuned']:.4f} ({100*v['rel']:+.2f} % [{100*v['ci'][0]:+.2f}, {100*v['ci'][1]:+.2f}])"
                                    for k, v in res.items()), flush=True)
    return res

tr_np = load(a.train, "train"); te_np = load(a.test, "test")
DROP = {int(x) for x in a.drop_test_turns.split(",") if x}
if DROP:
    km = np.array([int(t) % 100000 not in DROP for t in te_np["turn"]]); te_np = {k: v[km] for k, v in te_np.items()}
    print(f"test after dropping turns {sorted(DROP)}: {len(te_np['y'])} slots")
# validation = last val_frac of the training turns (by turn id), for step selection only
ut = np.unique(tr_np["turn"]); nval = max(1, int(len(ut) * a.val_frac)); vturns = set(ut[-nval:])
vm = np.array([t in vturns for t in tr_np["turn"]])
TR = to_dev({k: v[~vm] for k, v in tr_np.items()}); VA = to_dev({k: v[vm] for k, v in tr_np.items()}); TE = to_dev(te_np)
print(f"train slots {len(TR['y'])}  val slots {len(VA['y'])}  y-in-cands train {TR['ycand'].any(-1).float().mean():.3f} test {TE['ycand'].any(-1).float().mean():.3f}")

m = Head()
# Sanity: at slot 0 (pred = anchor, as in the engine) the engine's sampled draft is a draw from the engine's q,
# so if our stock q reproduces it, mean q(engine draft) ~= mean sum_c q_c^2; without the selector term it differs.
with torch.no_grad():
    s0 = TE["slot"] == 0
    B0 = {k: (v[s0] if torch.is_tensor(v) else None) for k, v in TE.items()}
    ed = torch.from_numpy(te_np["edraft"][te_np["slot"] == 0].astype(np.int64)).to(dev)
    for nm, sc in [("stock", m.scores(B0, stock=True)), ("lm-only", B0["cval"])]:
        q = torch.softmax(sc / a.tdraft, -1)
        qd = (q * (B0["cid"] == ed[:, None]).float()).sum(-1)
        print(f"sanity slot0 {nm}: mean log q(engine draft) {qd.clamp_min(1e-12).log().mean():.4f}  mean q(engine draft) {qd.mean():.4f}  mean sum q^2 {(q * q).sum(-1).mean():.4f}  draft-in-cands {(B0['cid'] == ed[:, None]).any(-1).float().mean():.3f}")
if a.mode == "head_cb":
    m.dpred = torch.nn.Embedding(pred_cb.shape[0], 256, device=dev); torch.nn.init.zeros_(m.dpred.weight)
    m.dsucc = torch.nn.Embedding(succ_cb.shape[0], 256, device=dev); torch.nn.init.zeros_(m.dsucc.weight)
params = [m.a, m.b] + ([] if a.mode == "scalar" else [m.dWg, m.A]) + \
         (list(m.dpred.parameters()) + list(m.dsucc.parameters()) if m.dpred is not None else [])
opt = torch.optim.AdamW([{"params": [m.a, m.b], "lr": a.slr, "weight_decay": 0.0},
                         {"params": params[2:], "lr": a.lr, "weight_decay": 0.0}])

def loss_fn(B, sc):
    lq = torch.log_softmax(sc / a.tdraft, -1)
    if a.loss == "ce":   # cross-entropy to the emitted token, slots where it is a candidate
        msk = B["ycand"].any(-1)
        return -(lq * B["ycand"].float()).sum(-1)[msk].mean()
    pc = B["pc"]
    if a.loss == "kl":   # KL(p_cand || q), p renormalised over the candidates
        z = pc.sum(-1, keepdim=True); msk = z[:, 0] > 1e-6
        pn = pc / z.clamp_min(1e-9)
        return (pn * (torch.log(pn.clamp_min(1e-12)) - lq)).sum(-1)[msk].mean()
    return -torch.minimum(lq.exp(), pc).sum(-1).mean()   # tv: maximise per-slot acceptance directly

def val_score():
    with torch.no_grad():
        al, _ = metrics(VA, m.scores(VA)); return float(al.mean())
with torch.no_grad():
    al0, _ = metrics(VA, m.scores(VA, stock=True))
print(f"val stock alpha {al0.mean():.4f}")
pool = torch.where(TR["intool"])[0] if a.gate else torch.arange(len(TR["y"]), device=dev)
print(f"training pool {len(pool)} slots" + (" (inside tool calls)" if a.gate else ""))
N = len(pool); best = (float(al0.mean()), {k: p.detach().clone() for k, p in m.state_dict().items()}, 0); t0 = time.time()
for step in range(1, a.steps + 1):
    idx = pool[torch.randint(0, N, (min(a.bs, N),), device=dev)]
    B = {k: (v[idx] if torch.is_tensor(v) else None) for k, v in TR.items()}
    loss = loss_fn(B, m.scores(B))
    reg = a.wd * ((m.dWg ** 2).sum() + (m.A ** 2).sum()) if a.mode != "scalar" else 0.0
    opt.zero_grad(); (loss + reg).backward(); opt.step()
    if step % 50 == 0 or step == a.steps:
        v = val_score()
        if v > best[0]:
            best = (v, {k: p.detach().clone() for k, p in m.state_dict().items()}, step)
        print(f"step {step} loss {loss.item():.4f} val alpha {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
m.load_state_dict(best[1]); print(f"best val step {best[2]} alpha {best[0]:.4f}")
print("a", [round(x, 3) for x in m.a.tolist()], "b", [round(x, 3) for x in m.b.tolist()],
      "|dWg|/|Wg|", round(float(m.dWg.norm() / Wg0.norm()), 4), "|A|/|Wg|", round(float(m.A.norm() / Wg0.norm()), 4))
with torch.no_grad():
    al0, t0_ = metrics(TE, m.scores(TE, stock=True)); al1, t1_ = metrics(TE, m.scores(TE)); sl = TE["slot_np"]
    print("TEST per-slot alpha stock/tuned:", " ".join(f"{i}:{al0[sl == i].mean():.3f}/{al1[sl == i].mean():.3f}" for i in range(7)))
with torch.no_grad():
    tr = report("train(in-sample)", TR, m.scores(TR, stock=True), m.scores(TR), boot=200)
    te = report("TEST", TE, m.scores(TE, stock=True), m.scores(TE))
print("JSON " + json.dumps(dict(args=vars(a), train=tr, test=te, best_step=best[2])))
if a.rounds:
    # Engine-level estimate on the test file's recorded verify rounds (VRF2, auto policy): on rounds that
    # verified the DFlash block (draft_kind 1), replace the stock block's teacher-forced expected accepted
    # drafts (truncated at the round's width k) by the tuned one; lookup rounds keep their measured result.
    d = dict(np.load(a.test[0].partition(":")[0]))
    with torch.no_grad():
        al0, _ = metrics(TE, m.scores(TE, stock=True)); al1, _ = metrics(TE, m.scores(TE))
    key = {}
    for i in range(len(te_np["y"])):
        key.setdefault((int(te_np["turn"][i]) % 100000, int(te_np["F"][i])), {})[int(te_np["slot"][i])] = i
    meas = 0; tok = 0; gain0 = 0.0; gain1 = 0.0; nd = 0; miss = 0; full = 0
    keep = np.array([int(t) not in DROP for t in d["r_turn"]])
    d = {k: (v[keep] if k.startswith("r_") else v) for k, v in d.items()}
    for t, p0, k, kind, acc in zip(d["r_turn"], d["r_p0"], d["r_k"], d["r_kind"], d["r_acc"]):
        tok += acc + 1
        if kind != 1 or k == 0:
            continue
        sl = key.get((int(t), int(p0)))
        if sl is None:
            miss += 1; continue
        nd += 1; e0 = e1 = 0.0; p0_ = p1_ = 1.0
        for j in range(k):
            if j not in sl:
                break
            p0_ *= al0[sl[j]]; p1_ *= al1[sl[j]]; e0 += p0_; e1 += p1_
        meas += acc; gain0 += e0; gain1 += e1
    R = len(d["r_k"])
    print(f"ROUNDS: {R} rounds, {tok} tokens, {tok / R:.3f} tok/round measured; DFlash-kind rounds {nd} (unmatched {miss}); "
          f"on them measured accepted {meas}, teacher-forced stock {gain0:.1f}, tuned {gain1:.1f}; "
          f"estimated tok/round with tuned head {(tok + gain1 - gain0) / R:.3f} ({100 * (gain1 - gain0) / tok:+.1f} %, same widths)")
if a.examples:
    import json as _j
    vocab = {v: k for k, v in _j.load(open(a.examples))["model"]["vocab"].items()}
    with torch.no_grad():
        s0 = m.scores(TE, stock=True).argmax(-1); s1 = m.scores(TE).argmax(-1)
        c0 = TE["cid"].gather(1, s0[:, None])[:, 0]; c1 = TE["cid"].gather(1, s1[:, None])[:, 0]
        bad = torch.where((c0 != TE["y"]) & (c1 == TE["y"]))[0][:40].tolist()
        from collections import Counter
        allbad = torch.where((c0 != TE["y"]) & (c1 == TE["y"]))[0].tolist()
        al0, _ = metrics(TE, m.scores(TE, stock=True)); al1, _ = metrics(TE, m.scores(TE))
        import re as _re
        tmpl = np.array([bool(_re.search(r"[<>=]|function|parameter|Ċ|tool_call", vocab.get(int(y), "")) or int(y) >= 248000)
                         for y in TE["y"].tolist()])
        for nm, mk in [("template tokens (<>=, function, parameter, newline, specials)", tmpl), ("other tokens", ~tmpl)]:
            print(f"alpha by target class, {nm}: share {mk.mean():.3f}  stock {al0[mk].mean():.3f}  tuned {al1[mk].mean():.3f}")
        print("fixed by tuning (y / stock-pick):", Counter((vocab.get(int(TE["y"][i]), "?"), vocab.get(int(c0[i]), "?")) for i in allbad).most_common(25))
if a.save:
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, a.save)
