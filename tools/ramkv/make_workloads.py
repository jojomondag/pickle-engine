#!/usr/bin/env python3
"""Build two ~190K-token chat prompts from this repo's own source (run in the repo root): wl/a.json asks for a
code trace, wl/b.json asks for a new kernel file. Used with sel_dump.patch to log block selections."""
import json, os
files = sorted(os.path.join(d, f) for root in ("src", "apps", "include", "tests")
               for d, _, fs in os.walk(root) for f in fs if f.endswith((".cpp", ".h", ".cu", ".md")))
out, tot = [], 0
for f in files:
    t = open(f, errors="replace").read()
    if tot + len(t) > 640_000: continue
    out.append(f"===== FILE: {f} =====\n{t}\n"); tot += len(t)
code = "".join(out)
qa = ("Above is the source of an inference engine. Trace exactly how one speculative decode step runs, from "
      "StepRunner::step down to the logits: name every function and source file involved in order, say what each "
      "QSA layer does with the indexer, the top-k block selection and the paged KV cache, and quote the relevant "
      "constants (block size, top blocks, page tokens, bytes per token for each KV format). Be precise and complete.")
qb = ("Above is the source of an inference engine. Write a complete new C++ source file "
      "src/kernels/qsa/kv_tier.cu, in the same style as the existing kernels, that implements a CUDA kernel "
      "`qsa_kv_gather_blocks` copying selected 4-token blocks (given int32 selected[T][512], counts[T]) for both KV "
      "heads from a K8V8 paged cache into a dense staging buffer, with the matching declaration comment for qsa.h. "
      "Use the real layout and constants from the code above.")
os.makedirs("wl", exist_ok=True)
for n, q in (("a", qa), ("b", qb)):
    json.dump([{"role": "user", "content": code + "\n\n" + q}], open(f"wl/{n}.json", "w"))
print(len(out), "files", tot, "chars")
