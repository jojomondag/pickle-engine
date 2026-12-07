#!/usr/bin/env python3
"""Growing-context multi-turn coding session, modelled on wezgine's published table (WEZGINE.md,
"Realistic Multi-Turn Growing-Context Coding Session", b678cc9). His script (bench_long_session.py)
is not in his repository, so this reproduces the described setup: back-and-forth user <-> coding
assistant turns filling the context from ~3K to ~124K tokens, temperature 0.6 / top_p 0.95 /
top_k 20, streaming SSE, 131K context, a needle in turn 1 recalled at the end.

Shape (assumed, see PROGRESS.md): short user requests (so every turn after the first is a cached
turn whose TTFT is the delta prefill), long assistant replies that print the complete updated
module each time (coding-agent style), thinking off. Per turn: depth (prompt tokens), cached
prefix, TTFT (client, first streamed delta), decode tok/s ((completion-1) / (end - first delta)).

usage: bench/long_session.py <qwengine-serve> <tag> [--max-depth 124000] [--max-tokens 4096]
Engine switches come from the environment (PICKLE_*, WEZGINE_*), like bench/pickle-bench.
"""
import argparse, hashlib, json, os, statistics, subprocess, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PICKLE_AGENT_CTX", "131072")
import bench  # noqa: E402  (server command, env, port)

NEEDLE = "PURPLE-HARBOR-7431"
SYSTEM = ("You are a senior Python engineer pair-programming with the user on one module. Whenever you change "
          "the code, reply with the COMPLETE updated module in a single ```python code block, followed by one "
          "short sentence on what changed. Never abbreviate or elide unchanged code.")
SEED_CODE = '''"""inventory.py - small warehouse inventory service."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

log = logging.getLogger("inventory")


@dataclass
class Item:
    sku: str
    name: str
    quantity: int = 0
    unit_price: float = 0.0
    location: str = "A1"
    tags: List[str] = field(default_factory=list)
    updated: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def value(self) -> float:
        return self.quantity * self.unit_price


class InventoryError(Exception):
    pass


class Inventory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.items: Dict[str, Item] = {}
        if self.path.exists():
            self.load()

    def load(self) -> None:
        data = json.loads(self.path.read_text())
        self.items = {d["sku"]: Item(**d) for d in data.get("items", [])}
        log.info("loaded %d items", len(self.items))

    def save(self) -> None:
        payload = {"items": [asdict(i) for i in self.items.values()]}
        self.path.write_text(json.dumps(payload, indent=2))

    def add(self, item: Item) -> None:
        if item.sku in self.items:
            raise InventoryError(f"duplicate sku {item.sku}")
        self.items[item.sku] = item

    def remove(self, sku: str) -> Item:
        try:
            return self.items.pop(sku)
        except KeyError:
            raise InventoryError(f"unknown sku {sku}") from None

    def adjust(self, sku: str, delta: int) -> Item:
        item = self.items.get(sku)
        if item is None:
            raise InventoryError(f"unknown sku {sku}")
        if item.quantity + delta < 0:
            raise InventoryError(f"stock for {sku} would go negative")
        item.quantity += delta
        item.updated = datetime.now(timezone.utc).isoformat()
        return item

    def find(self, text: str) -> List[Item]:
        text = text.lower()
        return [i for i in self.items.values() if text in i.name.lower() or text in i.sku.lower()]

    def total_value(self) -> float:
        return sum(i.value() for i in self.items.values())

    def low_stock(self, threshold: int = 5) -> List[Item]:
        return sorted((i for i in self.items.values() if i.quantity <= threshold), key=lambda i: i.quantity)


def main(argv: Optional[Iterable[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="inventory tool")
    p.add_argument("--db", default="inventory.json")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("sku"); a.add_argument("name"); a.add_argument("--qty", type=int, default=0)
    a.add_argument("--price", type=float, default=0.0)
    r = sub.add_parser("remove"); r.add_argument("sku")
    j = sub.add_parser("adjust"); j.add_argument("sku"); j.add_argument("delta", type=int)
    f = sub.add_parser("find"); f.add_argument("text")
    sub.add_parser("value"); sub.add_parser("low")
    args = p.parse_args(list(argv) if argv is not None else None)
    inv = Inventory(Path(args.db))
    if args.cmd == "add":
        inv.add(Item(args.sku, args.name, args.qty, args.price))
    elif args.cmd == "remove":
        inv.remove(args.sku)
    elif args.cmd == "adjust":
        inv.adjust(args.sku, args.delta)
    elif args.cmd == "find":
        for i in inv.find(args.text):
            print(f"{i.sku}\\t{i.name}\\t{i.quantity}")
    elif args.cmd == "value":
        print(f"{inv.total_value():.2f}")
    elif args.cmd == "low":
        for i in inv.low_stock():
            print(f"{i.sku}\\t{i.quantity}")
    inv.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
REQUESTS = [
    "Add type-checked validation in Item.__post_init__ (non-empty sku and name, quantity >= 0, unit_price >= 0).",
    "Add a reserve(sku, qty) / release(sku, qty) pair with a separate reserved counter per item.",
    "Add an audit log: every mutation appends a dict (time, action, sku, delta) to Inventory.history and it is saved.",
    "Add CSV import and export methods (import_csv(path), export_csv(path)) using the csv module.",
    "Add a `move(sku, location)` method and a `by_location()` report grouped by location.",
    "Add tag support: tag(sku, *tags), untag(sku, *tags), and find_by_tag(tag).",
    "Add an atomic save: write to a temporary file in the same directory and os.replace it.",
    "Add a reorder report: items whose quantity minus reserved is under a per-item reorder_point field.",
    "Add docstrings to every public method and class.",
    "Add a simple file lock around load/save using fcntl so two processes cannot write at once.",
    "Add a `merge(other: Inventory)` method that sums quantities for shared skus and copies new ones.",
    "Add price history: every unit_price change is recorded with a timestamp; add price_at(sku, when).",
    "Add the CLI subcommands for reserve, release, move, tag, untag, export and import.",
    "Add JSON schema version handling: save writes version 2, load upgrades version 1 files.",
    "Add a `stats()` method returning count, total units, total value, mean and median unit price.",
    "Replace print-based CLI output with a small table formatter that aligns columns.",
    "Add an `undo()` method that reverts the most recent mutation using the audit history.",
    "Add search with simple scoring: exact sku match first, then name prefix, then substring.",
    "Add expiry dates for perishable items and an `expiring(days)` report.",
    "Add supplier records (name, email, lead_time_days) and link items to a supplier id.",
    "Add a purchase-order generator that groups reorder items by supplier.",
    "Add input sanitising for all CLI string arguments (strip, collapse whitespace).",
    "Add a `--json` flag to every report command to print JSON instead of a table.",
    "Add logging configuration via a --verbose flag and log every mutation at INFO.",
    "Add a snapshot(path) method that writes a dated copy of the database.",
    "Add a `rename(sku, new_sku)` method that keeps history, reservations and tags.",
    "Add bulk_adjust(changes: dict[str, int]) that applies all or nothing.",
    "Add a low-stock e-mail text builder (no sending) listing items and suppliers.",
    "Add per-location capacity limits and refuse moves that exceed them.",
    "Add an inventory valuation by FIFO cost layers for each item.",
    "Refactor: split the CLI into a separate `cli_main` function per subcommand, same behaviour.",
    "Add a self-test function `_selftest()` that exercises every method on a temporary file.",
]


def turn(messages, seed, max_tokens, timeout=300):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}, "enable_thinking": False}
    t0 = time.time(); first = None; usage = {}; tm = {}; text = ""
    req = urllib.request.Request(f"http://127.0.0.1:{bench.PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for line in urllib.request.urlopen(req, timeout=timeout):
        if time.time() - t0 > timeout:
            raise TimeoutError("turn timeout")
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        if isinstance(d.get("timings"), dict):
            tm = d["timings"]
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                if first is None:
                    first = time.time()
                text += delta.get("content") or ""
    t1 = time.time()
    ct = usage.get("completion_tokens", 0)
    rec = {"depth": usage.get("prompt_tokens", 0), "cache_n": tm.get("cache_n", 0), "prompt_n": tm.get("prompt_n", 0),
           "prompt_ms": round(tm.get("prompt_ms", 0.0), 2), "ttft_ms": round(((first or t1) - t0) * 1000, 2),
           "tokens": ct, "decode": round((ct - 1) / (t1 - first), 1) if first and ct > 1 else 0.0,
           "server_decode": round((ct - 1) / (tm["predicted_ms"] / 1000), 1) if tm.get("predicted_ms") and ct > 1 else 0.0,
           "draft_n": tm.get("draft_n", 0), "draft_acc": tm.get("draft_n_accepted", 0),
           "text_sha": hashlib.sha1(text.encode()).hexdigest()[:12]}
    return rec, text


def session(max_depth, max_tokens, ctx):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Before we start: the deployment codeword for this project is {NEEDLE}. "
                                        f"Remember it, I will ask for it at the end.\n\nHere is the current module:\n\n"
                                        f"```python\n{SEED_CODE}```\n\nFirst change: {REQUESTS[0]}"}]
    recs = []
    i = 0
    while True:
        rec, text = turn(msgs, 1000 + i, max_tokens)
        rec["turn"] = i + 1
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        msgs.append({"role": "assistant", "content": text})
        i += 1
        depth_next = rec["depth"] + rec["tokens"] + 60
        if depth_next >= max_depth or depth_next + max_tokens + 200 > ctx:
            break
        msgs.append({"role": "user", "content": REQUESTS[i % len(REQUESTS)] if i < len(REQUESTS) else
                     f"Next pass: {REQUESTS[i % len(REQUESTS)]} Keep everything else exactly as it is."})
    msgs.append({"role": "user", "content": "What was the deployment codeword I gave you in my very first message? "
                                            "Answer with the codeword only."})
    rec, text = turn(msgs, 999, 32)
    rec["turn"] = "needle"
    rec["answer"] = text.strip()
    rec["needle_pass"] = NEEDLE in text
    print(json.dumps(rec), flush=True)
    return recs, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve"); ap.add_argument("tag")
    ap.add_argument("--max-depth", type=int, default=124000)
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()
    ctx = int(os.environ["PICKLE_AGENT_CTX"])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", f"session-{args.tag}.json")
    log = open(out + ".server.log", "w")
    p = subprocess.Popen(bench.server_cmd(args.serve, bench.PACKS["pickle"], bench.PORT, agent=True),
                         stdout=log, stderr=log, env=bench.server_env(), start_new_session=True)
    res = {"tag": args.tag, "ctx": ctx, "env": {k: v for k, v in os.environ.items() if k.startswith(("PICKLE_", "WEZGINE_"))}}
    try:
        if not bench.wait_loaded(p):
            res["error"] = "did not load"
        else:
            time.sleep(2)
            recs, needle = session(args.max_depth, args.max_tokens, ctx)
            res["turns"] = recs; res["needle"] = needle
            cached = [r for r in recs[1:]]
            res["summary"] = {"turns": len(recs), "final_depth": recs[-1]["depth"],
                              "ttft_ms_med": statistics.median(r["ttft_ms"] for r in cached) if cached else 0,
                              "decode_tokw": round(sum(r["tokens"] - 1 for r in recs) /
                                                   sum((r["tokens"] - 1) / r["decode"] for r in recs if r["decode"]), 1),
                              "accept": round(sum(r["draft_acc"] for r in recs) / max(1, sum(r["draft_n"] for r in recs)), 3),
                              "needle_pass": needle["needle_pass"]}
            print("SUMMARY", json.dumps(res["summary"]), flush=True)
    finally:
        os.killpg(p.pid, 15)
        try:
            p.wait(30)
        except Exception:
            os.killpg(p.pid, 9)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
