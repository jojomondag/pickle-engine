#!/usr/bin/env python3
"""Offline test (no GPU) for tools/best_merge.py: a worse run can never lower a best value.
  python3 tools/test_best_merge.py      -> prints PASS/FAIL per case, exit 1 on any failure
"""
import copy, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from best_merge import merge, SPEED  # noqa: E402

BEST = json.loads("""{"qa": 20, "code": 5, "svg": 1299, "codegen": 1133, "longcode": 1150, "chat": 692,
 "prose": 615, "prefill": 26474, "real": 859.2, "real_chat": 717.9, "real_code": 874.4, "real_mixed": 1045.8,
 "tag": "history", "custom_note": "kept"}""")
# iteration 32's aidator run (bench-i32-merge-a1): lower on every metric, that run REPLACED the bests
WORSE = {"qa": 20, "code": 5, "svg": 1297, "codegen": 1074, "chat": 637, "prose": 608, "longcode": 1076,
         "real_chat": 702.6, "real_code": 856.7, "real_mixed": 1044.6, "real": 856.7, "prefill": 26468}
fails = 0


def check(name, cond, detail=""):
    global fails
    print(("PASS  " if cond else "FAIL  ") + name + ("" if cond else f"  {detail}"))
    fails += not cond


def never_lower(old, new):
    return all(new.get(k) == v or (isinstance(v, (int, float)) and new.get(k) >= v)
               for k, v in old.items() if k in SPEED + ["qa", "code"])


m, ch = merge(BEST, WORSE, "worse")
check("worse run: nothing changes", m == BEST and ch == [], f"changes {ch}")

m, ch = merge(BEST, dict(WORSE, qa=17, code=3), "weak-quality")
check("weaker quality run: qa/code not lowered", m["qa"] == 20 and m["code"] == 5 and ch == [], f"{ch}")

m, ch = merge(BEST, dict(WORSE, svg=1310), "svg-win")
check("one metric better: only it is raised", ch == [("svg", 1299, 1310)] and m["svg"] == 1310
      and never_lower(BEST, m), f"{ch}")
check("  provenance kept per metric", m["best_tags"] == {"svg": "svg-win"} and m["tag"] == "history + svg-win"
      and m["custom_note"] == "kept", f"{m.get('best_tags')} {m.get('tag')}")

m2, ch2 = merge(m, dict(WORSE, chat=700), "chat-win")
check("  second win keeps the first's provenance", m2["best_tags"] == {"svg": "svg-win", "chat": "chat-win"}
      and m2["svg"] == 1310 and m2["chat"] == 700, f"{m2.get('best_tags')}")

m, ch = merge(BEST, dict(WORSE, svg=1400, qa=18), "fast-but-wrong")
check("faster run with QA 18: no speed best raised", ch == [] and m == BEST, f"{ch}")

m, ch = merge(BEST, dict(WORSE, svg=1400), "gate-fail", gate={"result": "FAIL"})
check("faster run that FAILED the gate: no speed best raised", ch == [] and m == BEST, f"{ch}")

m, ch = merge(BEST, dict(WORSE, svg=1400), "gate-pass", gate={"result": "PASS"})
check("faster run that passed the gate: raised", ch == [("svg", 1299, 1400)], f"{ch}")

m, ch = merge(BEST, dict(WORSE, real_agent2=880.0), "new-key")
check("a metric missing from the best file is added", m.get("real_agent2") == 880.0 and never_lower(BEST, m), f"{ch}")

m, ch = merge(BEST, {"qa": 20, "code": 5, "svg": None, "chat": "x"}, "garbage")
check("non-numeric values ignored", m == BEST and ch == [], f"{ch}")

# end to end through the CLI, the way bench/pickle-bench calls it: the file must not even be rewritten
with tempfile.TemporaryDirectory() as t:
    bf, rf = Path(t, "best.json"), Path(t, "bench-worse.json")
    bf.write_text(json.dumps(BEST, indent=1))
    rf.write_text(json.dumps({"pickle": WORSE, "identity": "x"}))
    before = bf.read_bytes()
    p = subprocess.run([sys.executable, str(HERE / "best_merge.py"), str(bf), str(rf), "worse"],
                       capture_output=True, text=True)
    check("CLI, worse run: exit 0 and best file byte-identical", p.returncode == 0 and bf.read_bytes() == before,
          p.stdout + p.stderr)
    check("CLI, worse run: says unchanged", "best file unchanged" in p.stdout, p.stdout)
    rf.write_text(json.dumps({"pickle": dict(WORSE, prefill=27000)}))
    p = subprocess.run([sys.executable, str(HERE / "best_merge.py"), str(bf), str(rf), "pf"],
                       capture_output=True, text=True)
    got = json.loads(bf.read_text())
    check("CLI, prefill win: only prefill raised, rest identical",
          got["prefill"] == 27000 and all(got[k] == BEST[k] for k in BEST if k not in ("prefill", "tag"))
          and "best prefill: 26474 -> 27000 (tag pf)" in p.stdout, p.stdout)
    p = subprocess.run([sys.executable, str(HERE / "best_merge.py"), str(bf), str(Path(t, "missing.json")), "m"],
                       capture_output=True, text=True)
    check("CLI, missing result: exit 1, best untouched", p.returncode == 1 and json.loads(bf.read_text()) == got)

print(f"== {'all passed' if not fails else str(fails) + ' failed'}")
sys.exit(1 if fails else 0)
