#!/usr/bin/env python3
"""Requests that exercise the snapshot shortcuts (run the server with PICKLE_VERIFY_STATE=1 and read
its "state check:" lines): conversations that continue where the last answer ended, a long prompt with
boundary snapshots, a one-token generation, streaming, and a switch between two conversations.
usage: state_check.py PORT"""
import json, sys, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
def ask(messages, mt=300, stream=False):
    body = {"model": "qwen4-35b-a3b", "stream": stream, "max_tokens": mt, "temperature": 0, "messages": messages}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600)
    if stream:
        content = reasoning = ""
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            for ch in json.loads(line[5:]).get("choices") or []:
                content += ch["delta"].get("content") or ""; reasoning += ch["delta"].get("reasoning_content") or ""
        return {"content": content, "reasoning_content": reasoning}
    return json.loads(r.read())["choices"][0]["message"]
def turn(msgs, user, **kw):
    msgs.append({"role": "user", "content": user})
    m = ask(msgs, **kw)
    a = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("reasoning_content"): a["reasoning_content"] = m["reasoning_content"]
    msgs.append(a)
    return a
filler = " ".join(f"Fact {i}: item {i * 7919 % 1000} weighs {i * 31 % 97} kilograms and is stored in bay {i % 53}." for i in range(700))
a = []
for q in ["Why is the sky blue? Two sentences.", "And why are sunsets red?", "Does that happen on Mars too?", "Summarize all of it in one line."]:
    turn(a, q)
b = [{"role": "system", "content": "Reference data:\n" + filler}]
turn(b, "How heavy is item number 3 in the list? One sentence.")
turn(b, "And where is it stored?", stream=True)
turn(a, "One more: what colour is the sky on Titan?")          # back to the first conversation
turn(b, "Say OK.", mt=1)                                         # one-token generation
turn(b, "Now name the last fact in the list.")
c = []
turn(c, "Write a Python function that reverses a string.", stream=True)
turn(c, "Make it handle None.", stream=True)
turn(b, "Thanks. Which bay holds fact 10?")
print("flows done")
