#!/usr/bin/env python3
"""Tokens per verify round from PICKLE_TRACE_STEPS server logs (numbers only).

  tools/steptrace_rounds.py SERVER.log [SERVER.log ...]

Every "steptrace R k=K acc=A d=... l=..." line is one verify round; l= holds the tokens it
committed. Prints rounds, tokens, tokens per round, mean drafts offered and accepted per round.
"""
import sys

rounds = toks = drafted = acc = 0
for path in sys.argv[1:]:
    for line in open(path, errors="replace"):
        i = line.find("steptrace ")
        if i < 0:
            continue
        f = line[i:].split()
        if f[1] == "first":
            continue
        k = int(f[2][2:])
        a = int(f[3][4:])
        lic = next(x for x in f if x.startswith("l="))[2:]
        rounds += 1
        toks += sum(1 for t in lic.split(",") if t)
        drafted += k
        acc += a
if rounds:
    print(f"rounds {rounds} tokens {toks} tok/round {toks / rounds:.3f} "
          f"drafted/round {drafted / rounds:.2f} accepted/round {acc / rounds:.2f}")
