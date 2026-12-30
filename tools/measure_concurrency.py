"""Several clients of one real model: the previous magnetar-server, and the new one with 1, 2 and 4 sessions.

usage: measure_concurrency.py <previous> <new> <models> <device> [tokens of a long answer] [repeats]
"""
import json, statistics, subprocess, sys, threading, time, urllib.request

previous, new, models, device = sys.argv[1:5]
TOKENS = int(sys.argv[5]) if len(sys.argv) > 5 else 600
REPEATS = int(sys.argv[6]) if len(sys.argv) > 6 else 5
MODEL = "qwen2.5-0.5b-instruct"
LONG = ["Write a long story about a lighthouse.", "Explain in detail how a sailing ship is built.",
        "Describe a long journey through the mountains.", "Write a long letter from a sailor to a friend."]
SHORT = "What is the capital of Japan?"
BIG = "Summarise this. " + "The sea was calm and the keeper lit the lamp before the ships came home. " * 45


class Server:
    def __init__(self, name, port, binary, *options):
        self.name, self.url = name, f"http://127.0.0.1:{port}"
        self.process = subprocess.Popen([binary, "--port", str(port), "--model-dir", models, "--device", device, *options],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started = time.time()
        while True:
            try:
                urllib.request.urlopen(self.url + "/health")
                break
            except OSError:
                assert self.process.poll() is None and time.time() - started < 300, f"{name} does not listen"
                time.sleep(0.05)
        self.post("/api/models/load", {"model": MODEL}).read()

    def post(self, path, body):
        request = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
        return urllib.request.urlopen(request)

    def ask(self, prompt, tokens):
        """The times of the pieces, from the request, and the text."""
        begin, times, text = time.time(), [], ""
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "stream": True}
        for line in self.post("/v1/chat/completions", body):
            if line.startswith(b"data: {"):
                piece = json.loads(line[6:])["choices"][0]["delta"].get("content")
                if piece:
                    times.append(time.time() - begin)
                    text += piece
        return begin, times, text

    def together(self, asks, gap):
        """Asks each (prompt, tokens) from a client of its own, `gap` seconds apart."""
        answers = [None] * len(asks)

        def client(index):
            answers[index] = self.ask(*asks[index])

        threads = [threading.Thread(target=client, args=(index,)) for index in range(len(asks))]
        for thread in threads:
            thread.start()
            time.sleep(gap)
        for thread in threads:
            thread.join()
        return answers


def say(text):
    print(f"[concurrency {device}] {text}", flush=True)


def middle(values):
    return f"{statistics.median(values):.2f} ({min(values):.2f}-{max(values):.2f})"


def per_token(times):
    return 1000 * (times[-1] - times[0]) / (len(times) - 1)


alone, others = {}, 0


def check(server, prompt, text):
    """Whether `prompt` gets the text it got first, alone."""
    global others
    if alone.setdefault(prompt, text) != text:
        others += 1
        say(f"{server.name}: ANOTHER TEXT for {prompt[:40]!r}: {text[:200]!r} not {alone[prompt][:200]!r}")


def measure(servers):
    for server in servers:
        server.ask("Hello", 16)
        for prompt, tokens in [(SHORT, 20), (BIG, 10), *((prompt, TOKENS) for prompt in LONG)]:
            check(server, prompt, server.ask(prompt, tokens)[2])
    if device == "cuda":
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout
        say(f"{' and '.join(server.name for server in servers)}: GPU memory {used.split(chr(10))}")

    single = {server.name: [] for server in servers}
    for turn in range(2 * REPEATS + 1):
        for server in servers if turn % 2 else servers[::-1]:
            _, times, _ = server.ask(LONG[0], TOKENS)
            single[server.name].append((1000 * times[0], per_token(times)))
    for name, runs in single.items():
        first, token = zip(*runs)
        say(f"{name}: one client: first token {middle(first)} ms, {middle(token)} ms per token")

    for label, second, tokens in (("a short question", SHORT, 20), ("a 700-token prompt", BIG, 10)):
        for server in servers:
            seen = {"first": [], "all": [], "token": [], "pause": []}
            for _ in range(REPEATS):
                a, b = server.together([(LONG[0], TOKENS), (second, tokens)], 0.6)
                check(server, LONG[0], a[2])
                check(server, second, b[2])
                seen["first"].append(1000 * b[1][0])
                seen["all"].append(max(a[0] + a[1][-1], b[0] + b[1][-1]) - a[0])
                seen["token"].append(per_token(a[1]))
                seen["pause"].append(1000 * max(y - x for x, y in zip(a[1], a[1][1:])))
            say(f"{server.name}: {label} during a long answer: its first token {middle(seen['first'])} ms; both done "
                f"{middle(seen['all'])} s; the long one {middle(seen['token'])} ms per token, longest pause {middle(seen['pause'])} ms")

    for server in servers:
        done = []
        for _ in range(REPEATS):
            answers = server.together([(prompt, TOKENS) for prompt in LONG], 0)
            for prompt, answer in zip(LONG, answers):
                check(server, prompt, answer[2])
            pieces = sum(len(answer[1]) for answer in answers)
            done.append(pieces / (max(begin + times[-1] for begin, times, _ in answers) - min(begin for begin, _, _ in answers)))
        say(f"{server.name}: four long answers at once: {middle(done)} pieces per second in all")


def more(sessions):
    return f"new, {sessions}", 18081 + sessions, new, "--max-active-sessions", str(sessions)


# Two at a time: four models do not fit in 12 GB with their histories.
for group in ([("previous", 18081, previous), more(1)], [more(2), more(4)]):
    servers = []
    try:
        for options in group:
            servers.append(Server(*options))
        measure(servers)
    finally:
        for server in servers:
            server.process.terminate()
            server.process.wait(60)
say(f"{others} answers differ from the one their request gets alone")
sys.exit(others > 0)
