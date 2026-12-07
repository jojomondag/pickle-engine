#!/usr/bin/env python3
"""Language-leakage test for the lm_head LoRA (sup-lmhead-lora): one fresh qwengine-serve (the bench's
server command), the prompts of bench/leak_prompts.json, each sent with every seed under the real
sampling settings pi sends (T 0.7, top_p 0.8, top_k 20; thinking off), responses saved to JSON.
Score them with bench/leak_report.py. Take the GPU lock around it (it does not lock itself):

  flock ~/.pickle-gpu.lock timeout 1200 python3 bench/leak_test.py SERVE OUT.json [--env K=V] [--langs sv,de]
"""
import argparse, json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve")
    ap.add_argument("out")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--langs", default="sv,de,ja,ko,th")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--port", type=int, default=8196)
    ap.add_argument("--think", action="store_true", help="thinking on (default off)")
    ap.add_argument("--greedy", action="store_true", help="temperature 0 (for the PICKLE_GREEDY_PROBE screen check)")
    a = ap.parse_args()
    extra = dict(kv.split("=", 1) for kv in a.env)
    prompts = json.load(open(os.path.join(HERE, "leak_prompts.json")))
    env = bench.server_env(extra)
    log = open(a.out + ".server.log", "w")
    p = subprocess.Popen(bench.server_cmd(a.serve, bench.PACKS["pickle"], a.port), stdout=log, stderr=log, env=env,
                         start_new_session=True)
    res = {"env": extra, "seeds": a.seeds, "max_tokens": a.max_tokens, "think": a.think,
           "sampling": "greedy" if a.greedy else {"temperature": 0.7, "top_p": 0.8, "top_k": 20}, "items": []}
    try:
        for _ in range(300):
            if p.poll() is not None:
                sys.exit(f"server died, see {log.name}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2)
                break
            except Exception:
                time.sleep(1)
        t0 = time.time()
        for lang in a.langs.split(","):
            for i, q in enumerate(prompts[lang]):
                for seed in (int(s) for s in a.seeds.split(",")):
                    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": q}],
                            "max_tokens": a.max_tokens, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                            "seed": seed, "enable_thinking": a.think}
                    if a.greedy:
                        body = {k: v for k, v in body.items() if k not in ("top_p", "top_k")}
                        body["temperature"] = 0
                    if not a.think:
                        body["reasoning_effort"] = "none"
                    r = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                               data=json.dumps(body).encode(),
                                               headers={"Content-Type": "application/json"})
                    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
                    c = d["choices"][0]
                    tm = d.get("timings") or {}
                    res["items"].append({"lang": lang, "i": i, "seed": seed, "prompt": q,
                                         "content": c["message"].get("content") or "",
                                         "reasoning": c["message"].get("reasoning_content") or "",
                                         "finish": c.get("finish_reason"),
                                         "tokens": d.get("usage", {}).get("completion_tokens", 0),
                                         "draft_n": tm.get("draft_n", 0),
                                         "draft_acc": tm.get("draft_n_accepted", 0),
                                         "predicted_ms": tm.get("predicted_ms", 0)})
            print(f"{lang}: done ({time.time() - t0:.0f} s)", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
