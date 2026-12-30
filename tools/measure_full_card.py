"""Requests whose histories do not fit on the card together: does one that finds no memory wait, or fail?

usage: measure_full_card.py <magnetar-server> <models> <device> [tokens each request reserves]
"""
import json, subprocess, sys, threading, time, urllib.error, urllib.request

binary, models, device = sys.argv[1:4]
RESERVED = int(sys.argv[4]) if len(sys.argv) > 4 else 130_000
MODEL = "qwen2.5-0.5b-instruct"
ASKS = [f"List the numbers from {start} to {start + 40}, separated by commas. Then stop." for start in (1, 101, 201, 301)]
URL = "http://127.0.0.1:18090"


def say(text):
    print(f"[full card {device}] {text}", flush=True)


def used():
    if device != "cuda":
        return 0
    seen = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return max(int(line) for line in seen.stdout.split())


def ask(prompt, tokens):
    begin, first, pieces, text, end = time.time(), None, 0, "", None
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "stream": True}
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        for line in urllib.request.urlopen(request):
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                if "choices" not in event:
                    return {"error": event}
                choice = event["choices"][0]
                end = choice.get("finish_reason") or end
                if choice["delta"].get("content"):
                    first = first or time.time() - begin
                    pieces += 1
                    text += choice["delta"]["content"]
    except urllib.error.HTTPError as error:
        return {"error": f"{error.code} {error.read()[:400]!r}"}
    return {"text": text, "first": first, "all": time.time() - begin, "pieces": pieces, "end": end}


def together(tokens):
    answers, peak, over = [None] * len(ASKS), [0], threading.Event()

    def client(index):
        answers[index] = ask(ASKS[index], tokens)

    def watch():
        while not over.is_set():
            peak[0] = max(peak[0], used())
            time.sleep(0.02)

    watcher = threading.Thread(target=watch)
    watcher.start()
    clients = [threading.Thread(target=client, args=(index,)) for index in range(len(ASKS))]
    for thread in clients:
        thread.start()
    for thread in clients:
        thread.join()
    over.set()
    watcher.join()
    return answers, peak[0]


server = subprocess.Popen([binary, "--port", "18090", "--model-dir", models, "--device", device, "--max-active-sessions", "4"])
failures = 0
try:
    while True:
        try:
            urllib.request.urlopen(URL + "/health")
            break
        except OSError:
            assert server.poll() is None, "the server stopped"
            time.sleep(0.05)
    alone = [ask(prompt, 600) for prompt in ASKS]
    for prompt, answer in zip(ASKS, alone):
        say(f"alone, 600 tokens reserved: {prompt[:40]!r}: {answer.get('pieces')} pieces, ends with {answer.get('end')}, {answer.get('error', '')}")
    say(f"memory in use after them: {used()} MiB")
    one = ask(ASKS[0], RESERVED)
    say(f"alone, {RESERVED} tokens reserved: {one.get('pieces')} pieces, {one.get('error', '')}; memory in use {used()} MiB")
    # Three of the first size fit (the model takes 131,072 tokens at most).
    # The first again at the end: what one round keeps for the next must not
    # stop it.
    for tokens in (RESERVED, 600, RESERVED):
        answers, peak = together(tokens)
        for index, answer in enumerate(answers):
            if "error" in answer or answer["text"] != alone[index]["text"]:
                failures += 1
                say(f"  request {index} FAILED or differs: {answer}")
            else:
                say(f"  request {index}: first piece after {answer['first']:.2f} s, whole after {answer['all']:.2f} s")
        say(f"four at once, {tokens} tokens reserved each: at most {peak} MiB in use")
finally:
    server.terminate()
    server.wait()
say(f"{failures} requests failed or got another answer")
sys.exit(1 if failures else 0)
