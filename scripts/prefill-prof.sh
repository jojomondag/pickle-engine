#!/bin/bash
# One-off: profile prefill phases with CUDA events. Machine-agnostic: runs wherever it is invoked
# (pickle-bench rsyncs the repo, so this works on aidator too). Borrows the GPU like pickle-bench does.
#   PICKLE_PREFILL_PROFILE=1 is set inside, so the build must include the profiler (forward/runtime).
set -u
cd "$(dirname "$0")/.."
export PATH=/opt/cuda/bin:$PATH
B=$HOME/Work/basalt-test
PORT=${PICKLE_PROF_PORT:-8097}
CHUNK=${PICKLE_PROF_CHUNK:-4096}
MODEL_DIR=${PICKLE_PROF_MODEL:-$B/ckpt/Qwen4-35B-A3B-OpenUncensored-NVFP4-qe}
DFLASH_DIR=${PICKLE_PROF_DFLASH:-$B/ckpt/Qwen4-35B-A3B-Dflash2}

# Give the GPU back to whatever the loop's server was using, if present.
had_ff=0; curl -fs -m 2 http://127.0.0.1:8090/v1/models >/dev/null && had_ff=1
if [[ $had_ff == 1 ]]; then
  [[ -x "$HOME/.local/bin/basalt-serve" ]] && "$HOME/.local/bin/basalt-serve" stop >/dev/null 2>&1
fi
[[ -x "$HOME/.local/bin/pi-qwen" ]] && "$HOME/.local/bin/pi-qwen" --stop >/dev/null 2>&1
command -v lact >/dev/null && { lact cli profile set serve >/dev/null 2>&1; sleep 2; }

PICKLE_PREFILL_PROFILE=1 ./build/apps/qwengine-serve \
  --model-dir "$MODEL_DIR" \
  --dflash-dir "$DFLASH_DIR" \
  --ctx 32768 --prefill-chunk $CHUNK --kv k8v8 --spec auto \
  --host 127.0.0.1 --port $PORT > /tmp/prefill-prof.log 2>&1 &
SRV=$!
for _ in $(seq 200); do
  curl -fs -m 3 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break
  sleep 3
done
python3 - "$PORT" "${PICKLE_PROF_REPEATS:-400}" <<'PY'
import json, sys, time, urllib.request
PORT = sys.argv[1]
FILLER = ("The history of the lighthouse goes back to ancient times, when fires were lit on hilltops to guide ships. "
          "Later, towers were built with lamps and lenses that could be seen from far away. ") * int(sys.argv[2])
body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Summarize this text in one sentence:\n\n" + FILLER}],
        "max_tokens": 30, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "enable_thinking": False}
r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                           {"Content-Type": "application/json"})
t0 = time.time(); first = None; usage = {}
for line in urllib.request.urlopen(r, timeout=600):
    line = line.decode().strip()
    if not line.startswith("data:") or line.endswith("[DONE]"): continue
    d = json.loads(line[5:])
    if d.get("timings"): usage = {"completion_tokens": d["timings"].get("predicted_n", 0), "prompt_tokens": d["timings"].get("prompt_n", 0)}
    if d.get("usage"): usage = d["usage"]
    ch = d.get("choices") or []
    if ch and ch[0]["delta"].get("content") and first is None: first = time.time()
t1 = time.time()
print(f"prefill_tokens={usage.get('prompt_tokens')} ttft={first - t0:.3f}s tok/s={usage.get('prompt_tokens', 0) / (first - t0):.0f}")
PY
sleep 1
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo "=== per-chunk phases (last chunk) ==="
grep "prefill-prof" /tmp/prefill-prof.log | tail -n 60
echo "=== TOTALS ==="
grep -A40 "TOTALS" /tmp/prefill-prof.log | tail -n 40
# give the GPU back
if [[ $had_ff == 1 ]]; then
  [[ -x "$HOME/.local/bin/basalt-serve" ]] && { "$HOME/.local/bin/basalt-serve" start >/dev/null 2>&1; for _ in $(seq 60); do curl -fs -m 2 http://127.0.0.1:8090/v1/models >/dev/null && break; sleep 1; done; }
fi
