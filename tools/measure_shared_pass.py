"""N long answers at once, for N in 1, 2, 4, 8, on two servers in turn: `previous` steps each session, `new` shares a pass."""
import json, statistics, subprocess, sys, threading, time, urllib.request
binaries, models, device, repeats = {"previous": sys.argv[1], "new": sys.argv[2]}, sys.argv[3], sys.argv[4], int(sys.argv[5])
TOKENS = int(sys.argv[6]) if len(sys.argv) > 6 else 100
MODEL = "qwen2.5-0.5b-instruct"
TOPICS = ["a lighthouse", "a clockmaker", "a mountain village", "a lost letter", "an old bridge", "a night train", "a small bakery", "a silent forest"]
PORTS = {"previous": 18431, "new": 18432}
STARTED = time.time()
servers = {n: subprocess.Popen([b, "--port", str(PORTS[n]), "--model-dir", models, "--device", device, "--max-active-sessions", "8"], stdout=open(f"/tmp/pass_{n}.log", "w"), stderr=subprocess.STDOUT) for n, b in binaries.items()}
def post(name, path, body):
    return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORTS[name]}{path}", json.dumps(body).encode(), {"content-type": "application/json"}))
def ask(name, i, out):
    times, text = [], ""
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"Tell me a long story about {TOPICS[i]}."}], "max_tokens": TOKENS, "stream": True}
    for line in post(name, "/v1/chat/completions", body):
        if line.startswith(b"data: {"):
            piece = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if piece: times.append(time.time()); text += piece
    out[i] = (times, text)
try:
    for name in servers:
        # Both servers compile their kernels first, on the same few cores.
        for _ in range(600):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORTS[name]}/health"); break
            except OSError: time.sleep(0.5)
            if servers[name].poll() is not None: break
        else: print(name, "never answered")
        print(name, "answers after", round(time.time() - STARTED, 1), "s", open(f"/tmp/pass_{name}.log").read()[-1500:], flush=True)
        post(name, "/api/models/load", {"model": MODEL}).read()
        ask(name, 0, {})
    alone, rates, steps, differ = {}, {}, {}, {}
    for repeat in range(repeats):
        for n in (1, 2, 4, 8):
            for name in (list(servers) if repeat % 2 == 0 else list(servers)[::-1]):
                out = {}; threads = [threading.Thread(target=ask, args=(name, i, out)) for i in range(n)]
                begin = time.time(); [t.start() for t in threads]; [t.join() for t in threads]
                end = max(t[-1] for t, _ in out.values())
                # From the last first token to the first last one: all decode.
                a, b = max(t[0] for t, _ in out.values()), min(t[-1] for t, _ in out.values())
                pieces = sum(sum(a < x <= b for x in t) for t, _ in out.values())
                rates.setdefault((n, name), []).append(pieces / (b - a)); steps.setdefault((n, name), []).append(1000 * n * (b - a) / pieces)
                for i, (_, text) in out.items():
                    if n == 1: alone.setdefault((name, i), text)
                    elif (name, i) in alone and alone[name, i] != text: differ[n, name] = differ.get((n, name), 0) + 1
        if repeat == 0:
            for name in servers:
                for i in range(1, 8):
                    out = {}; ask(name, i, out); alone[name, i] = out[i][1]
    for n in (1, 2, 4, 8):
        for name in servers:
            r, s = rates[n, name], steps[n, name]
            print(f"[{device}] {n} at once, {name}: {statistics.median(r):.1f} pieces/s ({min(r):.1f}-{max(r):.1f}), {statistics.median(s):.1f} ms a step; answers unlike alone: {differ.get((n, name), 0)}", flush=True)
    print("same answers alone on both:", all(alone["previous", i] == alone["new", i] for i in range(8)))
finally:
    for s in servers.values(): s.terminate(); s.wait()
