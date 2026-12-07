# Resources — the computers the living engine uses (2026-12-06)

The engine knows the compute it has: **two RTX 5090 machines** on one Tailscale tailnet.
It uses them **independently** — each is a full track that improves the engine — and
**syncs** by merging the winning lever to `main` (shared by both). Read this before
planning a lever; it is the engine's map of its own body.

## The two computers

| | **Desktop — JosefOmarchy** (`jojomondag`) | **Lab — aidator** (`ssh aidator1`) |
|---|---|---|
| GPU | RTX 5090, 32607 MiB | RTX 5090, 32607 MiB |
| Max SM clock | **3135 MHz** (LACT memory overclock) | 3105 MHz (no memory OC) |
| GPU shared with | quickshell, steam, screensaver, the 8090 server | nothing — clean |
| Noise | high (quickshell steals up to 15 %, P0/P1 swings) | low (the trusted lab) |
| Runs | the Fast Friend server on **:8090** = the brain of every local agent | benchmark candidates |
| Best file | `results/best.json` | `results/best-aidator.json` |
| Role | **Track B** — real-use validator + real-hardware feel | **Track A** — the Ralph loop A/B-benches here |

**Rule:** compare numbers **only within one machine** (each has its own best file).
A desktop confirmation counts only if it is > 5 % and the same sign as aidator's.

## How the engine uses them independently

- **Track A (the Ralph loop, on aidator):** the optimiser. Each iteration picks one
  lever, implements it on a branch, `bench/pickle-bench <tag>` benches it on aidator
  (the clean lab), compares with `results/best-aidator.json`, keeps or drops by the
  keep-rules. This is where the engine *finds* wins.
- **Track B (`bench/desktop-night.sh`, on the desktop):** the validator + real-hardware
  evolver. On a quiet window it stops the 8090 server, benches the **desktop's** 5090
  under real settings (sampling + thinking), and keeps `results/best.json` current. This
  is where the engine *confirms* wins on the hardware the user actually feels, and it
  evolves the desktop's own numbers independently of Track A.
- **Sync:** a lever Track A keeps is merged to `main`; Track B (and the live server) pick
  it up. A lever Track B confirms (> 5 %, same sign) cements it. The two tracks never
  block each other — they run on different machines.

## Reach them

| Action | Command |
|---|---|
| Bench a candidate on aidator (Track A) | `bench/pickle-bench <tag>` (default `PICKLE_HOST=aidator1`) |
| Bench on the desktop (Track B / force) | `PICKLE_HOST= bench/pickle-bench <tag>` |
| Run any GPU command on aidator | `bench/on-aidator '<cmd>'` |
| Profile on aidator | `bench/on-aidator 'qwengine-profile --kv4 ...'` |
| Bench a candidate switch (gated with the same env) | `bench/pickle-bench --env PICKLE_X=1 <tag>` |
| Numeric gate by hand / re-baseline after a promoted numeric change | `bench/on-aidator 'tools/pickle-gate check'` / `'tools/pickle-gate ref'` (docs/LIVING-ARCHITECTURE.md §6.2) |
| Restart Track B | `tmux new-session -d -s desktop-night bench/desktop-night.sh` |

pickle-bench runs ctest + the numeric gate (`gate:` lines, `"gate"` in the result json; `PICKLE_GATE=0`
skips it) and merges the best file per metric locally (`tools/best_merge.py`: never lowers a best, never
from a run with QA < 19, code < 4 or a gate FAIL). Each worktree benches in its own aidator checkout
(`Work/<worktree dir>`, override `PICKLE_REMOTE_DIR`), so parallel workers never build each other's code.

Hard rule: the desktop's GPU runs the model server (8090). The loop never puts GPU work
on the desktop except Track B's own bench cycle (which stops + restarts the server).

## The metrics they evolve against (the user's targets)

Greedy guardrail (docs/RESEARCH.md): **SVG ≥ 1278, code gen ≥ 1034, chat ≥ 501,
prose ≥ 413, prefill ≥ 17447 tok/s**. Quality: **QA ≥ 19/20, code ≥ 4/5**. Primary
target: **real-settings decode** under Fast Friend's real settings (sampling + thinking,
~600–800 tok/s), not the greedy number. Keep a lever only if real-settings decode
improves beyond noise AND no greedy metric is > 3 % below the best.

## Rented capacity — the engine can grow its own body

The two machines above are the engine's *fixed* body. It can also **rent** more RTX 5090s by the
hour, so the branching topology is not capped at two tracks. The site: **Vast.ai** — a marketplace
where independent hosts list their own 5090s and you rent them with credit you add ("sätter in
pengar").

| | Price | Notes |
|---|---|---|
| **Vast.ai** (the site) | 5090 from **$0.39/hr**, median **$0.67/hr** | ~419 on-demand offers / ~1 093 GPUs, high availability; per-second billing; storage + bandwidth extra; hosts vary in reliability (check host score, location, disk price) |
| Lium | $0.40–0.53/hr | marketplace, ~88 GPUs |
| RunPod Community | $0.69/hr | vetted third-party hosts |
| Salad / Clore.ai | $0.25–0.26/hr | interruptible (cheapest, can be preempted) |

Why a 5090 fits us: it is the **cheapest memory bandwidth per dollar** you can rent (1 792 GB/s),
and our MoE decode is bandwidth-bound. A rented 5090 runs the same engine as aidator's.

How the engine uses rented capacity: each rented 5090 is another **independent branch** — more
parallel lever trials (the SEIS branching topology scales to N machines), bigger long-context tests,
or a scratch box so the desktop/lab are never blocked. Rented hosts are warm-able but not trusted
as promotion evidence on their own; a lever still has to pass the aidator cold-boot gate. Add a
rented box to `docs/RESOURCES.md`'s table (with its `Phw` → its own identity) when one is hired.

## Always evolving

Neither track ever writes `RALPH: DONE` on its own; the user stops them with
`touch .ralph/stop`. The engine lives by continuously: find a win (Track A) → confirm it
on real hardware (Track B) → merge to main → serve it (8090) → measure the real-use
effect → repeat. The two machines are its two hands; the metrics above are its goal.