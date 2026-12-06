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
| Restart Track B | `tmux new-session -d -s desktop-night bench/desktop-night.sh` |

Hard rule: the desktop's GPU runs the model server (8090). The loop never puts GPU work
on the desktop except Track B's own bench cycle (which stops + restarts the server).

## The metrics they evolve against (the user's targets)

Greedy guardrail (docs/RESEARCH.md): **SVG ≥ 1278, code gen ≥ 1034, chat ≥ 501,
prose ≥ 413, prefill ≥ 17447 tok/s**. Quality: **QA ≥ 19/20, code ≥ 4/5**. Primary
target: **real-settings decode** under Fast Friend's real settings (sampling + thinking,
~600–800 tok/s), not the greedy number. Keep a lever only if real-settings decode
improves beyond noise AND no greedy metric is > 3 % below the best.

## Always evolving

Neither track ever writes `RALPH: DONE` on its own; the user stops them with
`touch .ralph/stop`. The engine lives by continuously: find a win (Track A) → confirm it
on real hardware (Track B) → merge to main → serve it (8090) → measure the real-use
effect → repeat. The two machines are its two hands; the metrics above are its goal.