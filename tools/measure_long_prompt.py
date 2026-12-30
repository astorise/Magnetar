"""One client with a long prompt: does reading it in parts, as a server that takes several requests does, cost it time?

usage: measure_long_prompt.py <magnetar-server> <models> <device> [repeats]
"""
import json, statistics, subprocess, sys, time, urllib.request

binary, models, device = sys.argv[1:4]
REPEATS = int(sys.argv[4]) if len(sys.argv) > 4 else 7
MODEL = "qwen2.5-0.5b-instruct"
LINE = "The sea was calm and the keeper lit the lamp before the ships came home. "


def say(text):
    print(f"[long prompt {device}] {text}", flush=True)


def ask(port, prompt):
    begin, first, text = time.time(), None, ""
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4, "stream": True}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    for line in urllib.request.urlopen(request):
        if line.startswith(b"data: {"):
            piece = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if piece:
                first = first or time.time() - begin
                text += piece
    return 1000 * first, text


servers = {}
try:
    for sessions in (1, 4):
        port = 18200 + sessions
        servers[sessions] = subprocess.Popen(
            [binary, "--port", str(port), "--model-dir", models, "--device", device, "--max-active-sessions", str(sessions)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health")
                break
            except OSError:
                assert servers[sessions].poll() is None, "the server stopped"
                time.sleep(0.05)
        ask(port, "Hello")
    for lines in (7, 15, 45, 130, 260):
        seen, texts = {1: [], 4: []}, set()
        for turn in range(REPEATS + 1):
            for sessions in (1, 4) if turn % 2 else (4, 1):
                # Another first word each time: no history is reused.
                first, text = ask(18200 + sessions, f"Story {turn}. " + LINE * lines + "Summarise this.")
                if turn:
                    seen[sessions].append(first)
                texts.add((turn, text))
        same = "same answers" if len(texts) == REPEATS + 1 else f"{len(texts)} ANSWERS for {REPEATS + 1} prompts"
        shown = "; ".join(f"{sessions} at once: {statistics.median(v):.1f} ms ({min(v):.1f}-{max(v):.1f})" for sessions, v in seen.items())
        say(f"about {16 * lines} tokens: first token with {shown}; {same}")
finally:
    for server in servers.values():
        server.terminate()
        server.wait()
