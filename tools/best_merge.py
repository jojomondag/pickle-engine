#!/usr/bin/env python3
"""best_merge.py -- fold one bench result into a machine's best file, PER METRIC, never lowering a best.

  tools/best_merge.py <best-file> <results/bench-TAG.json> <tag>     (bench/pickle-bench calls this)

Rules (iteration 33; iteration 32 saw a run replace bests with LOWER values):
  - speed metrics (higher is better): a best is only ever RAISED, and only by a run that holds quality
    (QA >= 19, code >= 4) and did not FAIL the numeric gate (bench json "gate": {"result": "FAIL"}).
  - LOWER_BETTER metrics (none today; the mechanism is here): only ever lowered, same conditions.
  - quality (qa, code): the best seen (max); a weaker run never lowers it (its own json keeps its numbers).
  - provenance: "best_tags" maps each metric to the tag that set its current best; "tag" (the old
    free-text history) gets this run's tag appended only when the run raised something.
  - unknown keys in the best file are kept as they are; the write is atomic (tmp + rename).
Prints the table and one "best K: old -> new (tag T)" line per raised metric. Exit 0, or 1 when the
result file is missing / unreadable.
"""
import json, os, sys, tempfile

SPEED = ["svg", "codegen", "longcode", "chat", "prose", "prefill", "real", "real_chat", "real_code", "real_mixed",
         "real_agent2", "real_agent2_nothink"]
LOWER_BETTER = []          # e.g. a latency key; only ever lowered
QUALITY = {"qa": 19, "code": 4}   # key -> minimum a run needs before its speed numbers can count
TARGET = {"svg": 1278, "codegen": 1034, "chat": 501, "prose": 413, "prefill": 17447}


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def merge(best, run, tag, gate=None):
    """Pure: returns (merged, changes) where changes = [(key, old, new)]. Never lowers a best."""
    merged = dict(best)
    tags = dict(best.get("best_tags") or {})
    changes = []
    quality_ok = all(num(run.get(k)) and run[k] >= lo for k, lo in QUALITY.items())
    gate_ok = not (isinstance(gate, dict) and gate.get("result") == "FAIL")
    for k in QUALITY:
        v = run.get(k)
        if num(v) and (not num(best.get(k)) or v > best[k]):
            changes.append((k, best.get(k), v)); merged[k] = v; tags[k] = tag
    for k in SPEED + LOWER_BETTER:
        v = run.get(k)
        if not num(v) or not quality_ok or not gate_ok:
            continue
        old = best.get(k)
        better = (not num(old)) or (v < old if k in LOWER_BETTER else v > old)
        if better:
            changes.append((k, old, v)); merged[k] = v; tags[k] = tag
    if changes:
        merged["best_tags"] = tags
        merged["tag"] = (best["tag"] + " + " + tag) if best.get("tag") else tag
    return merged, changes


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    best_file, res_file, tag = sys.argv[1:]
    try:
        d = json.load(open(res_file))
    except Exception as e:
        print(f"no result file ({res_file}: {e})"); return 1
    run = d.get("pickle", {})
    best = json.load(open(best_file)) if os.path.exists(best_file) else {}
    merged, changes = merge(best, run, tag, d.get("gate"))
    if changes:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(best_file)), prefix=".best.")
        with os.fdopen(fd, "w") as f:
            json.dump(merged, f, indent=1)
            f.write("\n")
        os.replace(tmp, best_file)
    print(f"metric   this    best          target(best engine)   ({best_file})")
    for k in list(QUALITY) + SPEED:
        if k in run or k in merged:
            print(f"{k:8s} {run.get(k, '-')!s:7s} {merged.get(k, '-')!s:13s} {TARGET.get(k, '')}")
    if not all(num(run.get(k)) and run[k] >= lo for k, lo in QUALITY.items()):
        print("(quality below QA 19 / code 4: this run cannot raise any speed best)")
    if isinstance(d.get("gate"), dict) and d["gate"].get("result") == "FAIL":
        print("(gate FAIL: this run cannot raise any speed best)")
    for k, old, new in changes:
        print(f"best {k}: {old} -> {new} (tag {tag})")
    if not changes:
        print(f"best file unchanged ({best_file})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
