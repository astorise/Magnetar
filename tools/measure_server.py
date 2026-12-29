"""Serves Qwen2.5-0.5B-Instruct with one magnetar-server and prints its times."""
import http.client, json, re, subprocess, sys, time

binary, models, device = sys.argv[1:]
MODEL, PORT = "qwen2.5-0.5b-instruct", 18081


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return "+".join(out.split()) + " MiB"
    except (OSError, subprocess.CalledProcessError):
        return "n/a"


def host(pid):
    return int(re.search(r"VmRSS:\s+(\d+)", open(f"/proc/{pid}/status").read())[1]) // 1024


def send(path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    c.request("GET" if body is None else "POST", path, body and json.dumps(body), {"content-type": "application/json"})
    return c.getresponse()


def note(text):
    print(f"[server {device}] {text}; host {host(server.pid)} MiB, GPU {gpu()}", flush=True)


print(f"[server {device}] before: GPU {gpu()}")
started = time.time()
server = subprocess.Popen([binary, "--port", str(PORT), "--model-dir", models, "--device", device])
try:
    while True:
        try:
            send("/health").read()
            break
        except OSError:
            assert server.poll() is None, "the server exited"
            assert time.time() - started < 300, "the server does not listen"
            time.sleep(0.05)
    note(f"listens after {time.time() - started:.2f} s")
    print(f"[server {device}]", json.loads(send("/api/system").read())["providers"])
    for turn in (1, 2):
        t = time.time()
        r = send("/api/models/load", {"model": MODEL})
        body = r.read().decode()
        assert r.status == 200, body
        note(f"load {turn}: {time.time() - t:.2f} s")
        questions = [("What is the capital of France? Answer in one word.", 8)] * 2
        if turn == 1:
            questions += [("Write three sentences about the sea.", 64), ("Write a long story about a lighthouse.", 400),
                          ("Write three sentences about the sea.", 64)]
        for question, budget in questions:
            t, at, text = time.time(), [], ""
            for line in send("/v1/chat/completions", {"model": MODEL, "stream": True, "max_tokens": budget,
                                                      "messages": [{"role": "user", "content": question}]}):
                line = line.decode().strip()
                if line.startswith("data: {"):
                    piece = json.loads(line[6:])["choices"][0]["delta"].get("content")
                    if piece:
                        at.append(time.time())
                        text += piece
            gaps = sorted(b - a for a, b in zip(at, at[1:])) or [0.0]
            note(f"first {1000 * (at[0] - t):.0f} ms, {len(at)} pieces, median {1000 * gaps[len(gaps) // 2]:.2f} ms, "
                 f"mean {1000 * sum(gaps) / len(gaps):.2f} ms, {text[:90]!r}")
        t = time.time()
        assert send("/api/models/unload", {"model": MODEL}).status == 200
        note(f"unload {turn}: {time.time() - t:.2f} s")
finally:
    server.terminate()
    print(f"[server {device}] exit {server.wait(60)}; GPU {gpu()}")
