"""What recording passes again costs a service: clients that ask one question after the other, and how each pass ran."""
import hashlib, json, random, statistics, subprocess, sys, threading, time, urllib.request
binary, models, device, seconds, drafts = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
# Clients whose answers follow a schema, then clients without one.
CLIENTS = [tuple(map(int, mix.split("+"))) for mix in sys.argv[6].split(",")]
SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}, "summary": {"type": "string"}, "points": {"type": "array", "items": {"type": "string"}}, "score": {"type": "integer"}}, "required": ["title", "summary", "points", "score"], "additionalProperties": False}
FOLLOWS = {"response_format": {"type": "json_schema", "json_schema": {"name": "text", "schema": SCHEMA}}}
MODEL = "qwen2.5-0.5b-instruct"
LOG = "/tmp/measure_captures.log"
server = subprocess.Popen([binary, "--port", "18470", "--model-dir", models, "--device", device, "--max-draft-tokens", drafts], stdout=open(LOG, "w"), stderr=subprocess.STDOUT)
TOPICS = ["a lighthouse", "the history of bread", "how a bicycle stays up", "a lost umbrella", "the tides", "a train station at night", "why leaves change colour", "an old map"]
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18470" + path, json.dumps(body).encode(), {"content-type": "application/json"})))
def question(rng):
    notes = " ".join(f"Note {i}: {rng.choice(TOPICS)} is worth {rng.randint(1, 99)} points." for i in range(rng.choice([0, 0, 2, 8, 15, 40])))
    return f"{notes} Write about {rng.choice(TOPICS)}."
def client(seed, end, done, rules={}):
    rng = random.Random(seed)
    while time.time() < end:
        begun = time.time()
        usage = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": question(rng)}], "max_tokens": rng.choice([40, 80, 120, 200]), **rules})["usage"]
        done.append((usage["prompt_tokens"], usage["completion_tokens"], time.time() - begun))
def passes(start):
    text = open(LOG).read()
    lines = [line.split() for line in text[start:].splitlines()]
    return [line[1:] for line in lines if line and line[0] == "[pass]"], [line[1:] for line in lines if line and line[0] == "[span]"], len(text)
try:
    for _ in range(900):
        try: urllib.request.urlopen("http://127.0.0.1:18470/health"); break
        except OSError: time.sleep(0.5)
    post("/api/models/load", {"model": MODEL})
    client(99, time.time() + 5, [])
    client(98, time.time() + 5, [], FOLLOWS)
    _, _, at = passes(0)
    # The same greedy questions whatever the version, four at a time.
    asked = [f"Question {i}: explain {TOPICS[i % 8]} in a few sentences." for i in range(24)]
    answers = [None] * len(asked)
    def greedy(rank):
        for i in range(rank, len(asked), 4):
            answers[i] = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": asked[i]}], "max_tokens": 96, "temperature": 0, **[FOLLOWS, {}, {"regex": "[a-zA-Z ,.]{20,400}"}, FOLLOWS][i % 4]})["choices"][0]["message"]["content"]
    threads = [threading.Thread(target=greedy, args=(rank,)) for rank in range(4)]
    [t.start() for t in threads]; [t.join() for t in threads]
    print("[greedy] " + " ".join(hashlib.sha256(answer.encode()).hexdigest()[:8] for answer in answers), flush=True)
    _, _, at = passes(0)
    for follow, free in CLIENTS:
        clients = follow + free
        done, begun = [], time.time()
        threads = [threading.Thread(target=client, args=(clients * 10 + i, begun + seconds, done, FOLLOWS if i < follow else {})) for i in range(clients)]
        [t.start() for t in threads]; [t.join() for t in threads]
        took = time.time() - begun
        ran, spans, at = passes(at)
        print(f"[{device}] {follow} constrained and {free} other clients, {len(done)} answers, prompts of {statistics.median(d[0] for d in done):.0f} tokens (median), {sum(d[1] for d in done) / took:.1f} tokens/s, {took:.1f} s")
        parts = {}
        for name, micros in spans: parts.setdefault(name, []).append(int(micros) / 1000)
        for name, values in sorted(parts.items(), key=lambda part: -sum(part[1])):
            print(f"    in {name}: {sum(values) / 1000:.2f} s, {len(values)} times, median {statistics.median(values):.3f} ms, highest {max(values):.1f} ms")
        print(f"    in none of them: {took - sum(map(sum, parts.values())) / 1000:.2f} s")
        times = {}
        for kind, rows, stage, micros in ran: times.setdefault((kind, int(rows)), {}).setdefault(stage, []).append(int(micros) / 1000)
        lost = 0
        for (kind, rows), stages in sorted(times.items()):
            base = statistics.median(stages["replay"]) if "replay" in stages else None
            for stage, values in sorted(stages.items()):
                extra = 0 if base is None or stage == "replay" else sum(values) - base * len(values)
                lost += extra
                print(f"    {kind} of {rows} rows, {stage}: {len(values)} passes, median {statistics.median(values):.2f} ms, {sum(values) / 1000:.2f} s" + (f", {extra / 1000:.2f} s more than replays" if extra else ""))
        print(f"    lost to passes that were not replayed: {lost / 1000:.2f} s of {took:.1f} s ({lost / took / 10:.1f} %)", flush=True)
finally:
    server.terminate(); server.wait()
    print("\n".join(line for line in open(LOG).read().splitlines() if not line.startswith(("[pass]", "[span]")))[-1500:])
