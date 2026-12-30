"""Tokens per second of 1, 2, 4 and 8 long answers asked at once.

One server binary runs three times side by side, and each measurement goes to
one of them at a time: `alone` decodes each session in its own step, `nodes`
decodes them in one pass run node by node, `replays` in one recorded pass.

    python3 -I tools/measure_shared_pass.py SERVER MODELS cuda|cpu REPEATS TOKENS
"""

import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

SERVER, MODELS, DEVICE = sys.argv[1:4]
REPEATS, TOKENS = map(int, sys.argv[4:6])
MODEL = "qwen2.5-0.5b-instruct"
TOPICS = ["a lighthouse", "a clockmaker", "a mountain village", "a lost letter",
          "an old bridge", "a night train", "a small bakery", "a silent forest"]
PORTS = {"alone": 18431, "nodes": 18432, "replays": 18433}
AT_ONCE = (1, 2, 4, 8)


def start(mode):
    log = open(f"/tmp/pass_{DEVICE}_{mode}.log", "w")
    command = [SERVER, "--port", str(PORTS[mode]), "--model-dir", MODELS,
               "--device", DEVICE, "--max-active-sessions", "8"]
    environment = {**os.environ, "MEASURED_PASS": mode}
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)


def post(mode, path, body):
    url = f"http://127.0.0.1:{PORTS[mode]}{path}"
    data = json.dumps(body).encode()
    return urllib.request.urlopen(
        urllib.request.Request(url, data, {"content-type": "application/json"}))


def ask(mode, topic, out):
    """The arrival times of the answer's pieces, and its text."""
    times, text = [], ""
    message = f"Tell me a long story about {TOPICS[topic]}."
    body = {"model": MODEL, "messages": [{"role": "user", "content": message}],
            "max_tokens": TOKENS, "stream": True}
    for line in post(mode, "/v1/chat/completions", body):
        if line.startswith(b"data: {"):
            piece = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if piece:
                times.append(time.time())
                text += piece
    out[topic] = (times, text)


def at_once(mode, count):
    """The answers of `count` requests, and the pieces per second while all of
    them decode: from the last first piece to the first last one."""
    out = {}
    threads = [threading.Thread(target=ask, args=(mode, topic, out)) for topic in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    begin = max(times[0] for times, _ in out.values())
    end = min(times[-1] for times, _ in out.values())
    pieces = sum(begin < at <= end for times, _ in out.values() for at in times)
    return out, pieces / (end - begin)


servers = {}
try:
    for mode in PORTS:
        servers[mode] = start(mode)
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORTS[mode]}/health")
                break
            except OSError:
                time.sleep(0.5)
            if servers[mode].poll() is not None:
                break
        print(mode, open(f"/tmp/pass_{DEVICE}_{mode}.log").read()[-900:], flush=True)
        post(mode, "/api/models/load", {"model": MODEL}).read()
        ask(mode, 0, {})
    alone, rates, unlike = {}, {}, {}
    for mode in PORTS:
        for topic in range(len(TOPICS)):
            out = {}
            ask(mode, topic, out)
            alone[mode, topic] = out[topic][1]
    for repeat in range(REPEATS):
        for count in AT_ONCE:
            modes = list(PORTS)
            shift = repeat % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                out, rate = at_once(mode, count)
                rates.setdefault((count, mode), []).append(rate)
                unlike[count, mode] = unlike.get((count, mode), 0) + sum(
                    text != alone[mode, topic] for topic, (_, text) in out.items())
    table = [f"### {MODEL}, {DEVICE}, {TOKENS} tokens, {REPEATS} repeats", "",
             "Pieces of text per second, median (range).", "",
             "| Answers at once | " + " | ".join(PORTS) + " |", "|---" * 4 + "|"]
    for count in AT_ONCE:
        cells = [f"{statistics.median(r):.1f} ({min(r):.1f}–{max(r):.1f})"
                 for r in (rates[count, mode] for mode in PORTS)]
        table.append(f"| {count} | " + " | ".join(cells) + " |")
    same = all(alone["alone", topic] == alone[mode, topic]
               for mode in PORTS for topic in range(len(TOPICS)))
    table += ["", f"Answers that differ from the same request alone: {sum(unlike.values())}.",
              f"The three modes give the same answers alone: {same}."]
    print("\n".join(table), flush=True)
    print("raw", json.dumps({f"{count} {mode}": [round(rate, 2) for rate in measured]
                             for (count, mode), measured in rates.items()}))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as file:
            file.write("\n".join(table) + "\n\n")
finally:
    for server in servers.values():
        server.terminate()
        server.wait()
