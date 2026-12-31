"""One server binary, with and without guessed tokens: a client alone, four at once, and one that arrives during a long answer."""
import json, re, statistics, subprocess, sys, threading, time, urllib.request
binary, models, device, repeats, prompts = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
DRAFTS = [int(d) for d in sys.argv[6].split(",")]
LIMIT = int(sys.argv[7])
MODEL = "qwen2.5-0.5b-instruct"
source = open(prompts).read()
def constant(name):
    raw = re.search(rf'const {name}: &str =\s*"((?:[^"\\]|\\.)*)";', source, re.S).group(1)
    return re.sub(r"\\\n\s*", "", raw).replace('\\"', '"').replace("\\n", "\n")
ASKS = {"code": constant("CODE"), "JSON": constant("JSON"), "story": constant("STORY")}
FOUR = [ASKS["code"], ASKS["JSON"], ASKS["story"], ASKS["code"].replace("one-line docstring", "short docstring")]
STARTED = time.time()
port = {d: 18440 + d for d in DRAFTS}
servers = {d: subprocess.Popen([binary, "--port", str(port[d]), "--model-dir", models, "--device", device, "--max-draft-tokens", str(d)], stdout=open(f"/tmp/guess_{d}.log", "w"), stderr=subprocess.STDOUT) for d in DRAFTS}
def post(d, path, body):
    return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port[d]}{path}", json.dumps(body).encode(), {"content-type": "application/json"}))
def body(prompt, stream, limit=LIMIT):
    return {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": limit, "stream": stream}
def whole(d, prompt):
    answer = json.load(post(d, "/v1/chat/completions", body(prompt, False)))
    return answer["choices"][0]["message"]["content"], answer["usage"]
def ask(d, prompt, out, key, limit=LIMIT):
    begin, times, text = time.time(), [], ""
    for line in post(d, "/v1/chat/completions", body(prompt, True, limit)):
        if line.startswith(b"data: {"):
            piece = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if piece: times.append(time.time()); text += piece
    out[key] = (begin, times, text)
def show(what, d, values, unit, digits=1):
    print(f"[{device}] {what}, up to {d} guesses: {statistics.median(values):.{digits}f} {unit} ({min(values):.{digits}f}-{max(values):.{digits}f})", flush=True)
try:
    for d in DRAFTS:
        for _ in range(900):
            try: urllib.request.urlopen(f"http://127.0.0.1:{port[d]}/health"); break
            except OSError: time.sleep(0.5)
            if servers[d].poll() is not None: break
        post(d, "/api/models/load", {"model": MODEL}).read()
        print(f"up to {d} guesses: ready after {time.time() - STARTED:.1f} s", flush=True)
    text, tokens = {}, {}
    for d in DRAFTS:
        for i, prompt in enumerate(list(ASKS.values()) + FOUR):
            got, usage = whole(d, prompt)
            text.setdefault(prompt, got); tokens.setdefault(prompt, usage["completion_tokens"])
            if i < 3: print(f"up to {d} guesses, {list(ASKS)[i]}: {usage}, same answer: {got == text[prompt]}", flush=True)
            elif got != text[prompt]: print("ANOTHER ANSWER", d, i)
    alone, four, first, pause, differ = {}, {}, {}, {}, 0
    for repeat in range(repeats):
        for d in (DRAFTS if repeat % 2 == 0 else DRAFTS[::-1]):
            for name, prompt in ASKS.items():
                out = {}; ask(d, prompt, out, 0); _, times, got = out[0]
                alone.setdefault((name, d), []).append((tokens[prompt] - 1) / max(times[-1] - times[0], 1e-3)); differ += got != text[prompt]
            out = {}; threads = [threading.Thread(target=ask, args=(d, p, out, i)) for i, p in enumerate(FOUR)]
            begin = time.time(); [t.start() for t in threads]; [t.join() for t in threads]
            end = max(times[-1] for _, times, _ in out.values())
            four.setdefault(d, []).append(sum(tokens[p] for p in FOUR) / (end - begin)); differ += sum(out[i][2] != text[p] for i, p in enumerate(FOUR))
            # A short question while the class is being rewritten.
            out = {}; long = threading.Thread(target=ask, args=(d, ASKS["code"], out, "long")); long.start()
            time.sleep(statistics.median([tokens[ASKS["code"]] / alone["code", d][-1] * 0.4]))
            ask(d, "What is the capital of France?", out, "short", 8); long.join()
            first.setdefault(d, []).append(1000 * (out["short"][1][0] - out["short"][0])); differ += out["long"][2] != text[ASKS["code"]]
    for name in ASKS:
        for d in DRAFTS: show(f"{name} alone", d, alone[name, d], "tokens/s")
    for d in DRAFTS: show("four at once", d, four[d], "tokens/s")
    for d in DRAFTS: show("first token of a client that arrives", d, first[d], "ms", 0)
    print("answers unlike the first server's:", differ)
finally:
    for s in servers.values(): s.terminate(); s.wait()
    for d in DRAFTS: print(open(f"/tmp/guess_{d}.log").read()[-600:])
