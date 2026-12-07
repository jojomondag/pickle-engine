#!/usr/bin/env bash
# test-pickle-release.sh — tests tools/pickle-release WITHOUT a GPU, the live :8090 or the live
# release dir: throwaway git repos, a fake basalt-serve and a fake OpenAI server on a free port
# whose behaviour per commit is scripted (right / wrong / empty / oom / crash).
#   tools/test-pickle-release.sh        # prints PASS/FAIL per case, exit 1 on any failure
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
rel_script="$here/pickle-release"
T=$(mktemp -d /tmp/pickle-release-test.XXXXXX)
trap '[[ -f $T/pid ]] && kill $(cat $T/pid) 2>/dev/null; pkill -f "$T/fake-server.py" 2>/dev/null; rm -rf "$T"' EXIT
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
fails=0; passes=0
ok()  { echo "PASS  $1"; passes=$((passes+1)); }
bad() { echo "FAIL  $1"; fails=$((fails+1)); }

# ---- fake server: GET /v1/models; POST /v1/chat/completions answers per $BEHAVIOR
cat > "$T/fake-server.py" <<'PY'
import http.server, json, os, re, sys
port, behavior = int(sys.argv[1]), sys.argv[2]
RIGHT = {"17*23": "391", "France": "Paris", "add(a, b)": "def add(a, b):\n    return a + b"}
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body):
        b = json.dumps(body).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200, {"data": [{"id": "qwen4-35b-a3b"}]})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = req["messages"][0]["content"]
        if behavior == "crash": os._exit(1)
        if behavior == "empty": text = ""
        elif behavior == "wrong": text = "banana " * 5
        else: text = next(v for k, v in RIGHT.items() if k in q)
        self._send(200, {"choices": [{"message": {"role": "assistant", "content": text}}]})
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
PY

# ---- fake basalt-serve: behaviour = $T/behavior.<sha of the release checkout> (default right)
cat > "$T/fake-serve" <<SH
#!/usr/bin/env bash
T=$T; PORT=$port
case \${1:-start} in
  stop) [[ -f \$T/pid ]] && { kill \$(cat \$T/pid) 2>/dev/null; while kill -0 \$(cat \$T/pid) 2>/dev/null; do sleep 0.05; done; rm -f \$T/pid; }
        echo stop >> \$T/serve-calls ;;
  start)
    curl -fs -m 1 http://127.0.0.1:\$PORT/v1/models >/dev/null 2>&1 && exit 0
    sha=\$(git -C \$T/rel rev-parse HEAD); b=\$(cat \$T/behavior.\$sha 2>/dev/null || echo right)
    echo "start \$sha \$b" >> \$T/serve-calls
    if [[ \$b == oom ]]; then echo "CUDA error: out of memory (cudaMalloc)" > \$T/serve.log; exit 0; fi
    echo "server starting" > \$T/serve.log
    nohup python3 \$T/fake-server.py \$PORT \$b >/dev/null 2>&1 &
    echo \$! > \$T/pid; disown ;;
esac
SH
chmod +x "$T/fake-serve"

export PICKLE_RELEASE_REPO=$T/repo PICKLE_RELEASE_REL=$T/rel PICKLE_RELEASE_SERVE=$T/fake-serve
export PICKLE_RELEASE_URL=http://127.0.0.1:$port PICKLE_RELEASE_LOCK=$T/gpu.lock
export PICKLE_RELEASE_SERVE_LOG=$T/serve.log PICKLE_RELEASE_START_TIMEOUT=5 PICKLE_RELEASE_ASK_TIMEOUT=5
export PICKLE_RELEASE_LOCK_TIMEOUT=3 PICKLE_RELEASE_LOCK_POLL=1 PICKLE_RELEASE_QUIET_TRIES=2 PICKLE_RELEASE_QUIET_WAIT=1
# build fails iff $T/buildfail.<sha> exists
export PICKLE_RELEASE_BUILD_CMD="test ! -e $T/buildfail.\$(git rev-parse HEAD)"
up() { curl -fs -m 1 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; }

# fresh world: repo with old commit released in rel (serving or not), new commit on main
setup() {  # setup <old-behavior> <new-behavior> <serving:1|0>
  [[ -f $T/pid ]] && "$T/fake-serve" stop >/dev/null
  rm -rf "$T/repo" "$T/rel" "$T"/behavior.* "$T"/buildfail.* "$T/serve-calls" "$T/serve.log" "$T/gpu.lock"
  git init -q -b main "$T/repo"; mkdir -p "$T/repo/results"
  git -C "$T/repo" -c user.email=t@t -c user.name=t commit -q --allow-empty -m old
  old=$(git -C "$T/repo" rev-parse HEAD)
  git -C "$T/repo" worktree add -q --detach "$T/rel" "$old"
  git -C "$T/repo" -c user.email=t@t -c user.name=t commit -q --allow-empty -m new
  new=$(git -C "$T/repo" rev-parse HEAD)
  echo "$1" > "$T/behavior.$old"; echo "$2" > "$T/behavior.$new"
  if [[ $3 == 1 ]]; then "$T/fake-serve" start; for _ in $(seq 50); do up && break; sleep 0.1; done; fi
  : > "$T/serve-calls"
}
run() { out=$("$rel_script" "$@" 2>&1); rc=$?; }
rejected() { grep -qsx "$new" "$T/repo/results/release-rejected.txt"; }
relhead() { git -C "$T/rel" rev-parse HEAD; }
check() {  # check <name> <want-rc> <want-relhead> <want-rejected:0|1> <want-up:0|1>
  local why=""
  [[ $rc == "$2" ]] || why="$why rc=$rc(want $2)"
  [[ $(relhead) == "$3" ]] || why="$why relhead=$(relhead | cut -c1-7)(want ${3:0:7})"
  if rejected; then [[ $4 == 1 ]] || why="$why rejected(want not)"; else [[ $4 == 0 ]] || why="$why not-rejected(want rejected)"; fi
  if up; then [[ $5 == 1 ]] || why="$why server-up(want down)"; else [[ $5 == 0 ]] || why="$why server-down(want up)"; fi
  [[ -n "$(awk -v i="$(stat -c %i "$T/gpu.lock" 2>/dev/null)" '$2=="FLOCK"{n=split($6,a,":"); if(a[n]==i) print}' /proc/locks)" ]] \
    && why="$why gpu-lock-still-held"
  if [[ -z $why ]]; then ok "$1"; else bad "$1:$why"; printf '%s\n' "$out" | sed 's/^/        | /'; fi
  [[ -n ${VERBOSE:-} ]] && printf '%s\n' "$out" | sed 's/^/        | /'
  return 0
}

echo "== decide() table (pure function)"
PICKLE_RELEASE_LIB=1 source "$rel_script"
set +e   # the sourced script turned on errexit; the harness handles failures itself
while read -r o nu na nua ou want; do
  got=$(decide "$o" "$nu" "$na" "$nua" "$ou")
  [[ $got == "$want" ]] && ok "decide $o $nu $na $nua $ou -> $got" || bad "decide $o $nu $na $nua $ou -> $got (want $want)"
done <<'TBL'
yes     no  empty no  yes noverdict:new-server-did-not-start
unknown no  empty no  no  noverdict:new-server-did-not-start
yes     yes ok    yes yes release
unknown yes ok    yes no  release
yes     yes wrong yes yes reject
yes     yes empty yes yes reject
no      yes empty yes yes noverdict:old-build-fails-too
no      yes wrong yes yes noverdict:old-build-fails-too
yes     yes wrong no  yes noverdict:new-server-died-during-check
unknown yes wrong yes no  noverdict:old-server-not-up
unknown yes wrong yes yes noverdict:old-build-unchecked
TBL

echo "== last_request_age() on a basalt-serve style log"
printf '%s\n' "2026-12-07 02:23:51.542 info [qwengine-serve] request 3 start chat stream=false" \
              "2026-12-07 02:23:51.621 info [qwengine-serve] request 3 done prompt=39" \
              "2026-12-07 02:25:13.066 info [qwengine-serve] server stopped" > "$T/serve.log"
a=$(PICKLE_RELEASE_NOW=$(date -d '2026-12-07 02:24:51' +%s) last_request_age)
[[ $a == 60 ]] && ok "last request 60 s ago -> $a" || bad "last request age $a (want 60)"
: > "$T/serve.log"; a=$(last_request_age); [[ $a == 999999 ]] && ok "no request in log -> $a" || bad "empty log -> $a"

echo "== full flow with a fake server"
setup right right 1; run
check "both right, serving -> released" 0 "$new" 0 1
grep -q "start $new" "$T/serve-calls" || bad "  (new build was never started)"

setup right oom 1; run
check "new server OOM at start -> no verdict, old serving again" 75 "$old" 0 1
grep -q "out of memory" <<<"$out" || bad "  (OOM not named in the output)"

setup right oom 0; run
check "night, server down, new OOM -> no verdict, stays down" 75 "$old" 0 0

setup empty empty 1; run
check "both builds empty (old serving) -> no verdict" 75 "$old" 0 1

setup empty empty 0; run
check "both builds empty (night, server down) -> no verdict" 75 "$old" 0 0

setup right wrong 1; run
check "new wrong, old right (serving) -> REJECTED, old serving" 1 "$old" 1 1

setup right empty 1; run
check "new empty, old right, new server up -> REJECTED" 1 "$old" 1 1

setup right wrong 0; run
check "night: new wrong, old right (checked after) -> REJECTED, left down" 1 "$old" 1 0

setup right crash 1; run
check "new server dies on the first request -> no verdict, old serving" 75 "$old" 0 1

setup right right 1; touch "$T/buildfail.$new"; run
check "build fails -> exit 1, not rejected, old checked out and serving" 1 "$old" 0 1

setup right right 1
( flock "$T/gpu.lock" sleep 8 ) & holder=$!; sleep 0.3
run
grep -q "start" "$T/serve-calls" && bad "  (server was restarted while the lock was busy)"
grep -q "stop" "$T/serve-calls" && bad "  (server was stopped while the lock was busy)"
pkill -P $holder 2>/dev/null; wait $holder 2>/dev/null
check "GPU lock busy past the timeout -> no verdict, old untouched and serving" 75 "$old" 0 1

setup right right 1
( flock "$T/gpu.lock" sleep 2 ) & holder=$!; sleep 0.3
PICKLE_RELEASE_LOCK_TIMEOUT=20 run
check "GPU lock busy, freed within the timeout -> waits, released" 0 "$new" 0 1
wait $holder 2>/dev/null

setup right right 1
out=$(flock "$T/gpu.lock" "$rel_script" 2>&1); rc=$?
check "caller holds the lock (flock wrapper) -> runs under it, released" 0 "$new" 0 1
grep -q "caller's GPU lock" <<<"$out" || bad "  (did not detect the parent's lock)"

setup right right 1
out=$(flock "$T/gpu.lock" "$rel_script" --no-lock 2>&1); rc=$?
check "--no-lock under a holder -> released" 0 "$new" 0 1

setup right right 1
out=$(exec 7>>"$T/gpu.lock"; flock 7; "$rel_script" 2>&1); rc=$?
check "an ancestor has the lock open, holder not provable -> no verdict at once" 75 "$old" 0 1
grep -q "pass --no-lock" <<<"$out" || bad "  (no --no-lock hint)"

setup right right 0
( exec 9>>"$T/gpu.lock"; flock 9; "$T/fake-serve" start )   # the server inherits the held lock fd
for _ in $(seq 50); do up && break; sleep 0.1; done; : > "$T/serve-calls"
run
check "lock held only by the live server (inherited fd) -> stop it, released" 0 "$new" 0 1

setup right right 1
echo "$(date '+%Y-%m-%d %H:%M:%S').000 info [qwengine-serve] request 7 start chat" > "$T/serve.log"
run
check ":8090 had a request just now -> no verdict, not stopped" 75 "$old" 0 1
grep -q "stop" "$T/serve-calls" && bad "  (server was stopped although in use)"

setup right right 1
echo "$(date -d '-5 min' '+%Y-%m-%d %H:%M:%S').000 info [qwengine-serve] request 7 done" > "$T/serve.log"
run
check ":8090 last request 5 min ago -> released" 0 "$new" 0 1

setup right right 1; echo "$new" > "$T/repo/results/release-rejected.txt"; run
check "commit rejected earlier -> exit 1, nothing touched" 1 "$old" 1 1

setup right right 1; run --dry-run
check "--dry-run -> nothing touched" 0 "$old" 0 1

echo "== numeric gate (fake gate: behaviour per release checkout in \$T/gate.<sha>)"
cat > "$T/fake-gate" <<SH
#!/usr/bin/env bash
sha=\$(git rev-parse HEAD); b=\$(cat $T/gate.\$sha 2>/dev/null || echo pass)
echo "gate \$sha" >> $T/gate-calls
curl -fs -m 1 http://127.0.0.1:$port/v1/models >/dev/null 2>&1 && echo "SERVER-UP-DURING-GATE" >> $T/gate-calls
echo "  argmax 8010/8010 = 1.0000, top-5 overlap 1.0000"
case \$b in
  pass)  echo "GATE PASS (numeric)"; exit 0 ;;
  fail)  echo "GATE FAIL (numeric): argmax 0.9180 < 0.99"; exit 1 ;;
  noref) echo "GATE NO-REFERENCE: no frozen reference for host x"; exit 3 ;;
  error) echo "GATE ERROR: gate dump failed"; exit 4 ;;
esac
SH
chmod +x "$T/fake-gate"
export PICKLE_RELEASE_GATE_CMD="$T/fake-gate"
gsetup() { setup "$1" "$2" "$3"; echo "$4" > "$T/gate.$new"; : > "$T/gate-calls"; }
gate_ran_on_new() { grep -q "gate $new" "$T/gate-calls" && ! grep -q SERVER-UP-DURING-GATE "$T/gate-calls"; }

gsetup right right 1 pass; run
check "gate PASS -> released" 0 "$new" 0 1
gate_ran_on_new || bad "  (gate did not run on the new build with :8090 stopped)"

gsetup right right 1 fail; run
check "gate FAIL -> REFUSED (exit 1), old serving, not in rejected file" 1 "$old" 0 1
grep -q "start $new" "$T/serve-calls" && bad "  (the new build was started although the gate failed)"
grep -q "pickle-gate ref" <<<"$out" || bad "  (no re-baseline hint)"

gsetup right right 0 fail; run
check "night: gate FAIL -> REFUSED, server left down" 1 "$old" 0 0

gsetup right right 1 fail; PICKLE_RELEASE_GATE_OVERRIDE=1 run
check "gate FAIL + PICKLE_RELEASE_GATE_OVERRIDE=1 -> released" 0 "$new" 0 1
grep -q OVERRIDDEN <<<"$out" || bad "  (override not reported)"

gsetup right right 1 noref; run
check "gate cannot run (no reference) -> warned, released on the answer check" 0 "$new" 0 1
grep -q "GATE COULD NOT RUN" <<<"$out" || bad "  (no-reference not reported clearly)"

gsetup right right 1 noref; PICKLE_RELEASE_GATE_REQUIRED=1 run
check "no reference + PICKLE_RELEASE_GATE_REQUIRED=1 -> no verdict, old serving" 75 "$old" 0 1

gsetup right right 1 error; run
check "gate ERROR on the new build -> no verdict, old serving" 75 "$old" 0 1

gsetup right wrong 1 pass; run
check "gate PASS but wrong answers -> still REJECTED by the answer check" 1 "$old" 1 1

gsetup right right 1 fail; PICKLE_RELEASE_GATE=0 run
check "PICKLE_RELEASE_GATE=0 -> gate skipped, released" 0 "$new" 0 1
[[ -s $T/gate-calls ]] && bad "  (gate ran although disabled)"

gsetup right right 1 fail; run --dry-run
check "--dry-run with a failing gate -> nothing touched, gate not run" 0 "$old" 0 1
[[ -s $T/gate-calls ]] && bad "  (gate ran in dry-run)"
grep -q "numeric gate" <<<"$out" || bad "  (dry-run does not mention the gate)"
unset PICKLE_RELEASE_GATE_CMD

echo "== $passes passed, $fails failed"
[[ $fails == 0 ]]
