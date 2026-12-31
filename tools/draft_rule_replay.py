#!/usr/bin/env python3
"""Replays recorded answers under several rules for guessing the next tokens, without a model.

usage: draft_rule_replay.py ANSWERS.jsonl... [--max-tokens 400] [--costs 1.13:0.21 1.52:0.2 2.5:0.2]

An answer is fixed by its request, whatever is guessed, so the guesses a rule makes over it, and the
ones that are right, follow from its tokens alone. Each line of ANSWERS.jsonl is one answer:
{"name": ..., "seed": ..., "prompt": [token ids], "answer": [token ids]}.

A rule is the lengths of the repeated run it guesses after: "1 to 3" guesses after the longest run of 1
to 3 tokens that occurred earlier, "3" after 3 tokens only. The rest is the Runtime's own policy
(`SpeculationController`): how many tokens it guesses, and when a request stops guessing.

A pass that checks k guesses costs P + G x k decode steps, and that depends on the machine. `--costs`
gives pairs P:G. The first two were fitted on timings of the optimized CPU Provider, on two machines;
the last stands for a Device where a pass is dear. The speed of an answer is relative to the same answer
without guesses: 1.0 gains nothing.
"""
import argparse
import json
import sys
from collections import deque

RULES = {"1 to 3": (1, 3), "2 to 3": (2, 3), "3": (3, 3), "3 to 4": (3, 4)}
WINDOW = 8
LEAST_ACCEPTED = 0.25


def guesses(history, count, shortest, longest):
    """Up to `count` tokens that followed the latest earlier occurrence of the longest repeated suffix."""
    length = len(history)
    if count == 0 or length < 2:
        return []
    for run in range(min(longest, length - 1), shortest - 1, -1):
        suffix = history[length - run:]
        for start in range(length - run - 1, -1, -1):
            if history[start:start + run] == suffix:
                return history[start + run:start + run + count]
    return []


def replay(prompt, answer, most, rule):
    """The decode steps without a guess, the guesses of each pass, and how many were right."""
    rungs = sorted({rung for rung in (1, 2, 4) if rung <= most} | {most})
    rung, guessing = len(rungs) - 1, True
    window = deque(maxlen=WINDOW)
    position, plain, passes, right = 1, 0, [], 0
    while position < len(answer):
        # The last token of a request comes from the target.
        room = len(answer) - position - 1
        drafts = []
        if guessing and room > 0:
            drafts = guesses(prompt + answer[:position], min(rungs[rung], room), *rule)
        if not drafts:
            plain += 1
            position += 1
            continue
        accepted = 0
        while accepted < len(drafts) and drafts[accepted] == answer[position + accepted]:
            accepted += 1
        passes.append(len(drafts))
        right += accepted
        position += accepted + 1
        if accepted == len(drafts):
            rung = min(rung + 1, len(rungs) - 1)
        elif 2 * accepted < len(drafts) and rung > 0:
            rung -= 1
        window.append((len(drafts), accepted))
        if len(window) == WINDOW:
            drafted = sum(it[0] for it in window)
            guessing = sum(it[1] for it in window) >= LEAST_ACCEPTED * drafted
    return plain, passes, right


def speed(record, most, rule, cost, tokens):
    answer = record["answer"][:tokens]
    plain, passes, _ = replay(record["prompt"], answer, most, rule)
    return (len(answer) - 1) / (plain + sum(cost[0] + cost[1] * drafts for drafts in passes))


def table(records, costs, tokens):
    lines = ["| A pass costs | Most guesses | Guess after | Mean speed | Slowest | Slower by more than 3 % |",
             "|---|---|---|---|---|---|"]
    for cost in costs:
        for most in (4, 7):
            for name, rule in RULES.items():
                speeds = [speed(record, most, rule, cost, tokens) for record in records]
                slower = sum(it < 0.97 for it in speeds)
                lines.append(f"| {cost[0]} + {cost[1]} x guesses | {most} | {name} | {sum(speeds) / len(speeds):.2f} "
                             f"| {min(speeds):.2f} | {slower} of {len(speeds)} |")
    return "\n".join(lines)


def main(arguments):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", nargs="+")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--costs", nargs="+", default=["1.13:0.21", "1.52:0.2", "2.5:0.2"])
    options = parser.parse_args(arguments)
    costs = [tuple(map(float, cost.split(":"))) for cost in options.costs]
    for path in options.answers:
        with open(path) as file:
            records = [json.loads(line) for line in file if line.strip()]
        print(f"{path}: {len(records)} answers\n")
        print(table(records, costs, options.max_tokens) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
