"""Tokens per second of a service, for several builds of its server in turn.

Clients ask one question after the other. Each build is started, asked the same
24 greedy questions, then given each number of clients for SECONDS. The builds
run in the order given, then backwards, then forwards again, ROUNDS times.

    python3 -I measure_service.py SERVERS MODELS cuda|cpu ROUNDS SECONDS MIXES NAME...

SERVERS holds a binary for each NAME. A mix is `clients whose answers follow a
JSON schema`+`other clients`, and MIXES separates them with commas.
"""
import collections, hashlib, json, os, random, statistics, subprocess, sys, threading, time, urllib.request

SERVERS, MODELS, DEVICE = sys.argv[1:4]
ROUNDS, SECONDS = int(sys.argv[4]), float(sys.argv[5])
MIXES = [tuple(map(int, mix.split("+"))) for mix in sys.argv[6].split(",")]
NAMES = sys.argv[7:]
MODEL, PORT = "qwen2.5-0.5b-instruct", 18470
TEXT = {"type": "string"}
SCHEMA = {"type": "object", "properties": {"title": TEXT, "summary": TEXT, "points": {"type": "array", "items": TEXT}, "score": {"type": "integer"}}, "required": ["title", "summary", "points", "score"], "additionalProperties": False}
FOLLOWS = {"response_format": {"type": "json_schema", "json_schema": {"name": "text", "schema": SCHEMA}}}
TOPICS = ["a lighthouse", "the history of bread", "how a bicycle stays up", "a lost umbrella", "the tides", "a train station at night", "why leaves change colour", "an old map"]


def post(path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(request))
    except urllib.error.HTTPError as error:
        raise SystemExit(f"{path}: {error.code} {error.read().decode()[:500]}")


def chat(content, tokens, **rules):
    return post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": tokens, **rules})


def question(rng):
    notes = " ".join(f"Note {i}: {rng.choice(TOPICS)} is worth {rng.randint(1, 99)} points." for i in range(rng.choice([0, 0, 2, 8, 15, 40])))
    return f"{notes} Write about {rng.choice(TOPICS)}."


def client(seed, end, done, rules):
    rng = random.Random(seed)
    while time.time() < end:
        usage = chat(question(rng), rng.choice([40, 80, 120, 200]), **rules)["usage"]
        done.append((usage["prompt_tokens"], usage["completion_tokens"]))


def in_threads(target, arguments):
    threads = [threading.Thread(target=target, args=each) for each in arguments]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]


def turn(name, rates, answers):
    log = f"{os.environ.get('RUNNER_TEMP', '/tmp')}/service.log"
    command = [f"{SERVERS}/{name}", "--port", str(PORT), "--model-dir", MODELS, "--device", DEVICE, "--max-active-sessions", "8"]
    server = subprocess.Popen(command, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(900):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health")
                break
            except OSError:
                time.sleep(0.2)
            if server.poll() is not None:
                raise SystemExit(open(log).read()[-3000:])
        post("/api/models/load", {"model": MODEL})
        client(99, time.time() + 3, [], {})
        if any(follow for follow, _ in MIXES):
            client(98, time.time() + 3, [], FOLLOWS)
        said = [None] * 24

        def greedy(rank):
            for i in range(rank, len(said), 4):
                said[i] = chat(f"Question {i}: explain {TOPICS[i % 8]} in a few sentences.", 96, temperature=0)["choices"][0]["message"]["content"]

        in_threads(greedy, [(rank,) for rank in range(4)])
        answers[name].append([hashlib.sha256(text.encode()).hexdigest()[:8] for text in said])
        for follow, free in MIXES:
            clients, done, begun = follow + free, [], time.time()
            in_threads(client, [(clients * 10 + i, begun + SECONDS, done, FOLLOWS if i < follow else {}) for i in range(clients)])
            rate = sum(tokens for _, tokens in done) / (time.time() - begun)
            rates[name, follow, free].append(rate)
            print(f"{name}: {follow}+{free} clients, {len(done)} answers, prompts of {statistics.median(prompt for prompt, _ in done):.0f} tokens (median), {rate:.1f} tokens/s", flush=True)
    finally:
        server.terminate()
        server.wait()


rates, answers = collections.defaultdict(list), collections.defaultdict(list)
for repeat in range(ROUNDS):
    for name in NAMES if repeat % 2 == 0 else NAMES[::-1]:
        turn(name, rates, answers)

table = [f"### {MODEL}, {DEVICE}, {ROUNDS} turns of {SECONDS:.0f} s", "", "Tokens per second: each turn, and the change of their mean from the build above.", "",
         "| Build | " + " | ".join(f"{free} clients" if not follow else f"{follow} with a schema, {free} without" for follow, free in MIXES) + " | Greedy answers unlike the build above's |", "| --- " * (len(MIXES) + 2) + "|"]
above = None
for name in NAMES:
    cells = []
    for follow, free in MIXES:
        now = rates[name, follow, free]
        change = "" if above is None else f" ({statistics.mean(now) / statistics.mean(rates[above, follow, free]) * 100 - 100:+.1f} %)"
        cells.append(", ".join(f"{rate:.1f}" for rate in now) + change)
    unlike = "" if above is None else str(sum(a != b for a, b in zip(answers[name][0], answers[above][0])))
    steady = all(each == answers[name][0] for each in answers[name])
    table.append(f"| {name} | " + " | ".join(cells) + f" | {unlike}{'' if steady else ', and they change between turns'} |")
    above = name
print("\n".join(table), flush=True)
print("raw", json.dumps({f"{name} {follow}+{free}": [round(rate, 2) for rate in measured] for (name, follow, free), measured in rates.items()}))
if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(summary, "a") as file:
        file.write("\n".join(table) + "\n\n")
