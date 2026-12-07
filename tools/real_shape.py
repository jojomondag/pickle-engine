#!/usr/bin/env python3
"""Aggregate SHAPE of the user's recorded Fast Friend turns (pi sessions, provider pickleengine).

Prints numbers only (percentiles, shares, generic harness tool names, argument-key names, the first word of
bash commands when it is a common shell tool); never message text. The sessions are private: run it on the
desktop, keep the output out of the repo unless it is aggregates like these.

  tools/real_shape.py [--since 2026-12-06T14:00] [--sessions ~/.pi/agent/sessions] [--json OUT]

Copy share: a character of a tool-call argument counts as copied when it lies inside a >= 12-character
substring present verbatim in the conversation before the turn (the turn's own earlier calls included);
copied runs are reported by length in characters.
"""
import argparse, glob, json, os, statistics
from collections import Counter

COMMON = set("ls cat head tail grep rg sed awk find cd git python python3 pip make cmake nvidia-smi ssh curl echo "
             "wc sort uniq diff cp mv rm mkdir touch chmod ps kill pkill sleep tmux journalctl systemctl docker npm "
             "node cargo go bash sh timeout flock du df free top htop jq tee xargs which file stat date env export "
             "for while if test true source tar unzip wget scp rsync nproc uname lsof ss ip ping hyprctl".split())
SHINGLE = 12


def text_of(c):
    if isinstance(c, str):
        return c
    out = []
    for p in c or []:
        if isinstance(p, dict):
            out.append(p.get("text") or p.get("thinking") or "")
            if p.get("type") == "toolCall":
                out.append(json.dumps(p.get("arguments") or {}))
    return "\n".join(out)


def pct(xs, ps=(10, 25, 50, 75, 90, 99)):
    if not xs:
        return {}
    s = sorted(xs)
    return {f"p{p}": s[min(len(s) - 1, int(len(s) * p / 100))] for p in ps} | {"mean": round(sum(s) / len(s), 1),
                                                                              "n": len(s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default="~/.pi/agent/sessions")
    ap.add_argument("--since", default="2026-12-06T14:00")
    ap.add_argument("--copy-sample", type=int, default=600, help="turns sampled for the copy analysis")
    ap.add_argument("--json")
    a = ap.parse_args()
    out_tok, prompt, delta_tok, delta_share, ncalls = [], [], [], [], []
    think = total = 0
    tools, keys, first_word, poll = Counter(), Counter(), Counter(), 0
    arg_chars, val_chars = Counter(), []
    copy_runs, copy_chars, all_chars = Counter(), 0, 0
    per_hour = Counter(), Counter()
    sampled = []
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(a.sessions), "*", "*.jsonl"))):
        rows = []
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        by_id = {r.get("id"): r for r in rows if r.get("id")}
        prev_calls = None
        for r in rows:
            m = r.get("message") or {}
            if m.get("role") != "assistant" or m.get("provider") != "pickleengine":
                continue
            ts = str(r.get("timestamp", ""))
            hour = ts[:13]
            th = any(p.get("type") == "thinking" and p.get("thinking") for p in m.get("content") or [])
            per_hour[0][hour] += 1
            per_hour[1][hour] += th
            if ts < a.since:
                continue
            u = m.get("usage") or {}
            total += 1
            think += th
            out_tok.append(u.get("output") or 0)
            p = (u.get("input") or 0) + (u.get("cacheRead") or 0)
            prompt.append(p)
            delta_tok.append(u.get("input") or 0)
            delta_share.append((u.get("input") or 0) / p if p else 0)
            calls = [x for x in m.get("content") or [] if x.get("type") == "toolCall"]
            ncalls.append(len(calls))
            sig = json.dumps([(c.get("name"), c.get("arguments")) for c in calls], sort_keys=True)
            poll += bool(calls) and sig == prev_calls
            prev_calls = sig
            for c in calls:
                tools[c.get("name")] += 1
                for k, v in (c.get("arguments") or {}).items():
                    keys[(c.get("name"), k)] += 1
                    vs = v if isinstance(v, str) else json.dumps(v)
                    arg_chars[c.get("name")] += len(vs)
                    if c.get("name") == "bash" and k == "command":
                        val_chars.append(len(vs))
                        w = vs.strip().split()[:1]
                        first_word[w[0] if w and w[0] in COMMON else "(other)"] += 1
            if calls:
                sampled.append((path, r, by_id))
    # copy analysis on an even sample
    step = max(1, len(sampled) // a.copy_sample)
    for path, r, by_id in sampled[::step]:
        ctx, cur = [], by_id.get(r.get("parentId"))
        while cur is not None and len(ctx) < 400:
            mm = cur.get("message") or {}
            ctx.append(text_of(mm.get("content")))
            if cur.get("type") == "compaction":
                ctx.append(cur.get("summary", ""))
                break
            cur = by_id.get(cur.get("parentId"))
        hay = "\n".join(reversed(ctx))
        sh = {hay[i:i + SHINGLE] for i in range(0, max(0, len(hay) - SHINGLE + 1))}
        for c in (x for x in r["message"].get("content") or [] if x.get("type") == "toolCall"):
            for v in (c.get("arguments") or {}).values():
                s = v if isinstance(v, str) else json.dumps(v)
                cov = [False] * len(s)
                for i in range(0, len(s) - SHINGLE + 1):
                    if s[i:i + SHINGLE] in sh:
                        for j in range(i, i + SHINGLE):
                            cov[j] = True
                all_chars += len(s)
                copy_chars += sum(cov)
                run = 0
                for x in cov + [False]:
                    if x:
                        run += 1
                    elif run:
                        copy_runs[min(run // 10 * 10, 200)] += 1
                        run = 0
                sh.update(s[i:i + SHINGLE] for i in range(0, max(0, len(s) - SHINGLE + 1)))
    res = {"since": a.since, "turns": total, "think_share": round(think / max(1, total), 3),
           "output_tokens": pct(out_tok), "prompt_tokens": pct(prompt), "delta_tokens": pct(delta_tok),
           "delta_share": {k: round(v, 4) if isinstance(v, float) else v for k, v in pct(delta_share).items()},
           "calls_per_turn": dict(Counter(ncalls)), "polling_identical_share": round(poll / max(1, total), 3),
           "tools": dict(tools.most_common()), "arg_keys": {f"{t}.{k}": n for (t, k), n in keys.most_common(20)},
           "arg_chars_by_tool": dict(arg_chars), "bash_command_chars": pct(val_chars),
           "bash_first_word": dict(first_word.most_common(25)),
           "copy_char_share": round(copy_chars / max(1, all_chars), 3),
           "copy_run_chars_hist": dict(sorted(copy_runs.items())),
           "think_share_by_hour": {h: f"{per_hour[1][h]}/{per_hour[0][h]}" for h in sorted(per_hour[0])[-36:]}}
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
