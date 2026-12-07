#!/usr/bin/env python3
"""Iteration 33 W2, step 4: cheap upper-bound proxy for body-level drafter training on real turns.
A low-rank residual adapter on the drafter's final normalized hidden state, h' = h + (h U) V (rank R, V = 0 at
start), stands in for fine-tuning the last drafter layer's output: it moves the LM logits over the whole draft
vocabulary (so it can change WHICH tokens are candidates, unlike W5's selector head) and the selector input.
Trained with soft cross-entropy to the target's filtered p over the 32K draft vocabulary, on training sessions;
writes copies of the lab files with h replaced by h' (bf16) so recall_cands.py + recall_eval.py score held-out
sessions exactly like the stock drafter.
usage: recall_body.py --train-sess LIST --val-sess LIST --labs a.lab.npz b.lab.npz --out-dir DIR [--rank 256]
PRIVATE: outputs derive from the user's turns. Keep them in ~/scratch."""
import argparse, os, time
import numpy as np, torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--labs", nargs="+", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--train-sess", required=True); ap.add_argument("--val-sess", required=True)
ap.add_argument("--rank", type=int, default=256); ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--pos-weight", default="", help="comma list of 7 per-block-position loss weights (e.g. the stock prefix-acceptance profile)")
ap.add_argument("--model-dir", default=os.path.expanduser("~/Work/basalt-test/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe"))
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(0)
SB, SC = 248044, 32
D0 = np.concatenate([np.arange(32768 - SC), np.arange(SB, SB + SC)])
pos = np.full(248320, -1, np.int64); pos[D0] = np.arange(len(D0))
W = safe_open(os.path.join(a.model_dir, "model-00003-of-00003.safetensors"), "pt").get_tensor("lm_head.weight")
W0 = W[torch.from_numpy(D0)].float()
trs = [int(x) for x in a.train_sess.split(",")]; vas = [int(x) for x in a.val_sess.split(",")]

H, P, S, SL = [], [], [], []
for f in a.labs:
    z = np.load(f)
    m = np.isin(z["sess"], trs + vas)
    H.append(z["h"][m]); S.append(z["sess"][m]); SL.append(z["slot"][m])
    pid = pos[np.clip(z["pid"][m], 0, 248319)]; pp = z["pp"][m].copy(); pp[(z["pid"][m] < 0) | (pid < 0)] = 0
    P.append((pid, pp))
H = np.concatenate(H); S = np.concatenate(S); SL = np.concatenate(SL)
PW = np.array([float(x) for x in a.pos_weight.split(",")] if a.pos_weight else [1.0] * 7, np.float32)
PID = np.concatenate([p[0] for p in P]); PP = np.concatenate([p[1] for p in P])
tr = np.where(np.isin(S, trs))[0]; va = np.where(np.isin(S, vas))[0]
print(f"train {len(tr)} val {len(va)} slots", flush=True)
U = torch.nn.Parameter(torch.randn(2048, a.rank) / 2048 ** 0.5); V = torch.nn.Parameter(torch.zeros(a.rank, 2048))
opt = torch.optim.AdamW([U, V], lr=a.lr, weight_decay=0.0)


def batch(ix):
    h = torch.from_numpy(H[ix].astype(np.int16)).view(torch.bfloat16).float()
    pid = torch.from_numpy(PID[ix]).clamp_min(0); pp = torch.from_numpy(PP[ix] * PW[SL[ix]][:, None])
    return h, pid, pp


def loss_of(h, pid, pp, adapt=True):
    if adapt:
        h = h + (h @ U) @ V
    lsm = torch.log_softmax(h @ W0.T, -1)
    return -(lsm.gather(1, pid) * pp).sum(-1).mean()


vix = va[np.random.default_rng(0).choice(len(va), min(8192, len(va)), replace=False)]
vb = batch(vix)
with torch.no_grad():
    best = (loss_of(*vb, adapt=False).item(), None, 0)
print(f"val soft-CE stock {best[0]:.4f}", flush=True)
t0 = time.time(); rng = np.random.default_rng(1)
for step in range(1, a.steps + 1):
    loss = loss_of(*batch(tr[rng.integers(0, len(tr), a.bs)]))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 25 == 0:
        with torch.no_grad():
            v = loss_of(*vb).item()
        if v < best[0]:
            best = (v, (U.detach().clone(), V.detach().clone()), step)
        print(f"step {step} train {loss.item():.4f} val {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
print(f"best val step {best[2]} soft-CE {best[0]:.4f}")
os.makedirs(a.out_dir, exist_ok=True)
if best[1] is None:
    raise SystemExit("adapter never beat stock on validation")
Ub, Vb = best[1]
for f in a.labs:
    z = np.load(f); d = {k: z[k] for k in z.files}
    h = torch.from_numpy(d["h"].astype(np.int16)).view(torch.bfloat16)
    out = []
    with torch.no_grad():
        for s0 in range(0, len(h), 16384):
            x = h[s0:s0 + 16384].float(); out.append((x + (x @ Ub) @ Vb).to(torch.bfloat16).view(torch.int16).numpy())
    d["h"] = np.concatenate(out).view(np.uint16)
    o = os.path.join(a.out_dir, os.path.basename(f)); np.savez(o, **d); print("wrote", o)
