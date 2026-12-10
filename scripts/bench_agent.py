#!/usr/bin/env python3
"""Long-context agentic benchmark across the P100 model lanes.

Tests the thing that actually matters for agents, not a toy:

  A. RETRIEVAL  - a fact buried at ~99.7% through a ~52K-token corpus.
                  A 32K window physically cannot see it. Answers are unguessable
                  (random IDs), so a correct answer proves the text was read.

  B. TOOL USE   - same large context, plus a tool schema. Checks the model still
                  emits a structured tool_calls payload under context pressure
                  rather than describing the call in prose.

Usage: python bench_agent.py --port 8118 --label "Qwen3-30B-A3B 32K"
"""
import argparse
import json
import time
import urllib.error
import urllib.request

CORPUS = "/home/user/bench/corpus_raw.txt"

QUESTION = (
    "The corpus above is a concatenation of many files. "
    "In the critical findings log, what is the internal identifier of the only "
    "machine in the fleet running the Sandy Bridge EDAC controller? "
    "Answer with the identifier only, on one line."
)
EXPECT = "NODE-KESTREL-9"

TOOL_Q = "What is the weather in Dallas? Use the tool."
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}]


def call(port, messages, tools=None, max_tokens=200, timeout=900):
    body = {"messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": False}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:300], "elapsed": time.time() - t0}
    except Exception as e:
        return {"error": str(e)[:300], "elapsed": time.time() - t0}
    return {"resp": r, "elapsed": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--corpus-tokens", type=int, default=0,
                    help="if >0, truncate corpus to roughly this many tokens")
    a = ap.parse_args()

    corpus = open(CORPUS, encoding="utf-8", errors="replace").read()
    if a.corpus_tokens:
        corpus = corpus[: a.corpus_tokens * 4]
    approx_tokens = len(corpus) // 4

    print(f"\n=== {a.label} (port {a.port}) ===")
    print(f"  corpus: {len(corpus)} chars ~{approx_tokens} tokens")

    # ---- A. retrieval ----
    msgs = [{"role": "user", "content": corpus + "\n\n" + QUESTION}]
    r = call(a.port, msgs)
    if "error" in r:
        print(f"  [A] RETRIEVAL: ERROR -> {r['error'][:200]}")
    else:
        d = r["resp"]
        ans = (d["choices"][0]["message"].get("content") or "").strip()
        u = d.get("usage", {})
        t = d.get("timings", {})
        hit = EXPECT.lower() in ans.lower()
        print(f"  [A] RETRIEVAL: {'PASS' if hit else 'FAIL'}  "
              f"({r['elapsed']:.0f}s)")
        print(f"      prompt_tokens={u.get('prompt_tokens')} "
              f"completion={u.get('completion_tokens')}")
        if t:
            print(f"      prompt t/s={t.get('prompt_per_second',0):.1f} "
                  f"decode t/s={t.get('predicted_per_second',0):.1f}")
        print(f"      answer: {ans[:160]!r}")

    # ---- B. tool use under the same pressure ----
    msgs2 = [{"role": "user", "content": corpus + "\n\n" + TOOL_Q}]
    r2 = call(a.port, msgs2, tools=TOOLS, max_tokens=150)
    if "error" in r2:
        print(f"  [B] TOOL USE: ERROR -> {r2['error'][:200]}")
        return
    d2 = r2["resp"]
    m = d2["choices"][0]["message"]
    tc = m.get("tool_calls")
    print(f"  [B] TOOL USE: {'PASS' if tc else 'FAIL'}  ({r2['elapsed']:.0f}s)")
    if tc:
        try:
            args = json.loads(tc[0]["function"]["arguments"])
            print(f"      call: {tc[0]['function']['name']}({args})")
        except Exception:
            print(f"      call raw: {str(tc)[:160]}")
    else:
        print(f"      no tool_calls; said: {str(m.get('content'))[:140]!r}")


if __name__ == "__main__":
    main()
