"""Held-out check of the judge: do the new JUDGE_RULES agree with the hand labels more
often than the old ones?

    caffeinate -i venv/bin/python -m scripts.judge_check   # start, or resume after Ctrl-C
    python -m scripts.judge_check --report                 # results so far, no LLM calls
    python -m scripts.judge_check --all                    # also the answers used for tuning
    python -m scripts.judge_check --limit 1                # stop after N verdicts

"new" is JUDGE_RULES in src/config.py; "old" is data/judge_rules_old.txt, the rules as
of commit 31fa8c1. Held-out labels are the Stage 6 ones (no "prompt" field): the new
rules were tuned on later answers. The old rules were written after auditing Stage 6
answers, so if anything this set favours them.

Every verdict is appended to out/judge_check.jsonl as soon as it is ready, so stopping
loses at most the one in progress. Changing the rules or the judge model starts afresh
for that combination.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from src.config import ASK_CITY, JUDGE_LLM, JUDGE_RULES
from src.evaluation import is_ask_city, is_refusal, judge_answers
from src.LLMCaller import LLMCaller

HAND_LABELS = Path("data/hand_labels.json")
OLD_RULES = Path("data/judge_rules_old.txt")
PROGRESS = Path("out/judge_check.jsonl")


def split_labels(labels: list[dict]) -> tuple[list[dict], list[dict]]:
    """(held-out, tuning) labels, without the ones judge_answers grades by rule."""
    judged = [lab for lab in labels if lab["verdict"] is not None and lab["expected_answer"] != ASK_CITY
              and not is_refusal(lab["model_answer"]) and not is_ask_city(lab["model_answer"])]
    return [lab for lab in judged if "prompt" not in lab], [lab for lab in judged if "prompt" in lab]


def verdict_key(model: str, rules: str, label: dict) -> str:
    parts = [model, rules, label["question"], label["expected_answer"], label["model_answer"]]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def load_done(path: Path) -> dict[str, dict]:
    """Saved verdicts by key. A line cut short by a crash is skipped, so it is judged again."""
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[record["key"]] = record
    return done


def pending(model: str, labels: list[dict], rules: dict[str, str], done: dict) -> list[tuple[str, dict]]:
    # One prompt at a time: Ollama reuses the processed system prompt between calls.
    return [(name, lab) for name, text in rules.items() for lab in labels
            if verdict_key(model, text, lab) not in done]


class _JudgeWithRules:
    """Adapts LLMCaller to judge_answers, with the given rules."""

    def __init__(self, caller, rules: str):
        self.caller, self.rules = caller, rules

    def judge(self, question, expected_answer, system_answer):
        return self.caller.judge(question, expected_answer, system_answer, rules=self.rules)


def run(caller, labels: list[dict], rules: dict[str, str], path: Path, limit: int | None = None) -> None:
    todo = pending(caller.model_name, labels, rules, load_done(path))
    print(f"{len(labels) * len(rules) - len(todo)} verdicts saved, {len(todo)} to go", flush=True)
    path.parent.mkdir(exist_ok=True)
    start = time.monotonic()
    with path.open("a", encoding="utf-8") as f:
        if f.tell():
            f.write("\n")  # ends a line cut short; blank lines are skipped when loading
        for i, (name, lab) in enumerate(todo[:limit], start=1):
            judged = judge_answers(_JudgeWithRules(caller, rules[name]), [lab])[0]
            record = {"key": verdict_key(caller.model_name, rules[name], lab), "rules": name,
                      "judge": caller.model_name, "question": lab["question"], "model_answer": lab["model_answer"],
                      "hand": lab["verdict"], "verdict": judged["verdict"], "reasoning": judged["reasoning"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            per_verdict = (time.monotonic() - start) / i
            print(f"[{i}/{len(todo)}] {name}: judge {judged['verdict']}, hand {lab['verdict']}"
                  f" | {per_verdict:.0f} s each, {per_verdict * (len(todo) - i) / 3600:.1f} h left", flush=True)


def compare(model: str, labels: list[dict], rules: dict[str, str], done: dict) -> dict:
    """Agreement with the hand labels, on the answers judged with both prompts."""
    result = {"n": 0, "new": 0, "old": 0, "only_new": 0, "only_old": 0}
    for lab in labels:
        records = {name: done.get(verdict_key(model, text, lab)) for name, text in rules.items()}
        if None in records.values():
            continue
        new, old = (records[name]["verdict"] == lab["verdict"] for name in ("new", "old"))
        result["n"] += 1
        result["new"] += new
        result["old"] += old
        result["only_new"] += new and not old
        result["only_old"] += old and not new
    return result


def report(model: str, groups: dict[str, list[dict]], rules: dict[str, str], done: dict) -> None:
    for group, labels in groups.items():
        r = compare(model, labels, rules, done)
        print(f"\n{group}: {r['n']} of {len(labels)} answers judged with both prompts")
        if r["n"]:
            print(f"  new rules agree with you on {r['new']} ({r['new'] / r['n']:.0%}), old on {r['old']} ({r['old'] / r['n']:.0%})")
            print(f"  only new agrees: {r['only_new']}, only old agrees: {r['only_old']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the old and new judge rules on hand-labelled answers.")
    parser.add_argument("--all", action="store_true", help="also judge the answers used for tuning, after the held-out ones")
    parser.add_argument("--report", action="store_true", help="only print the results so far")
    parser.add_argument("--limit", type=int, help="stop after N new verdicts")
    parser.add_argument("--judge-model", default=JUDGE_LLM, help=f"Ollama model for the judge (default {JUDGE_LLM})")
    args = parser.parse_args()

    held_out, tuning = split_labels(json.loads(HAND_LABELS.read_text(encoding="utf-8")))
    groups = {"held-out": held_out, **({"tuning": tuning} if args.all else {})}
    rules = {"new": JUDGE_RULES, "old": OLD_RULES.read_text(encoding="utf-8")}
    try:
        if not args.report:
            for group, labels in groups.items():
                print(f"{group}:", end=" ")
                run(LLMCaller(args.judge_model), labels, rules, PROGRESS, args.limit)
    except KeyboardInterrupt:
        print("\nstopped; run the same command to resume")
    report(args.judge_model, groups, rules, load_done(PROGRESS))


if __name__ == "__main__":
    main()
