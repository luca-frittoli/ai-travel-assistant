"""Stage 8b: compare the current system with its LlamaIndex version.

    python -m scripts.compare_versions speed     # start-up and search time of each version
    python -m scripts.compare_versions answers   # write a sheet of answers to grade blind (needs Ollama)
    python -m scripts.compare_versions score     # totals, once every grade is filled in

Blind grading: out/blind_sheet.json holds 12 questions, each with the two versions' answers
as A and B in random order. Fill in grade_A and grade_B with "correct", "partial" or "incorrect",
without opening out/blind_key.json, which says which version wrote which answer.
The sheet has every gradable question where the two versions differ at hit@3, filled up with
random others. Each answer is one sample: the model words it differently every time.

Top-level imports are kept light: `speed` times each version's own imports.
"""
import argparse
import json
import random
import statistics
import time
from multiprocessing import get_context
from pathlib import Path

OUT = Path("out")
SHEET = OUT / "blind_sheet.json"
KEY = OUT / "blind_key.json"
VERSIONS = ("current", "llamaindex")
GRADES = ("correct", "partial", "incorrect")
# saved by scripts.evaluate --retrieval-only --rewrite
RUNS = {"current": "retrieved_hybrid_city_detect_rewrite_rev2_{}.json",
        "llamaindex": "retrieved_llamaindex_city_detect_rewrite_final_{}.json"}


def load_version(version: str):
    if version == "llamaindex":
        from src.llamaindex_version.system import load_llamaindex_pipeline
        return load_llamaindex_pipeline()
    from src.default_system import load_default_pipeline
    return load_default_pipeline()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- speed

def time_version(version: str, questions: list[str]) -> tuple[float, float]:
    """(start-up seconds, mean search seconds), without rewriting. Run it in a new process.

    Start-up is imports, loading and a first search, so parts loaded on first use count too.
    """
    start = time.perf_counter()
    pipeline = load_version(version)
    pipeline.rewriter = None
    pipeline.retrieve_chunks(question=questions[0], city=None)
    ready = time.perf_counter()
    for question in questions:
        pipeline.retrieve_chunks(question=question, city=None)
    return ready - start, (time.perf_counter() - ready) / len(questions)


def speed(rounds: int = 5) -> None:
    from scripts.evaluate import EVAL_SETS, load_eval_set
    questions = [q["question"] for q in load_eval_set(EVAL_SETS["eval"])]
    times = {version: [] for version in VERSIONS}
    for _ in range(rounds):
        for version in VERSIONS:   # one at a time, or they would slow each other down
            with get_context("spawn").Pool(1) as pool:
                times[version].append(pool.apply(time_version, (version, questions)))
    print(f"median (min-max) of {rounds} runs, {len(questions)} questions, no rewriting")
    for version, runs in times.items():
        startup, search = zip(*runs)
        print(f"{version:<12} start-up {statistics.median(startup):.2f} s ({min(startup):.2f}-{max(startup):.2f})"
              f"   search {statistics.median(search) * 1000:.1f} ms ({min(search) * 1000:.1f}-{max(search) * 1000:.1f})")


# --------------------------------------------------------------------------- answers

def gradable(question: dict) -> bool:
    """False if the guides don't have the answer, or if both versions will ask for the city."""
    return question["section"] is not None and not question.get("needs_city")


def split_by_hit(questions: list[dict], current: list[dict], llamaindex: list[dict]) -> tuple[list[dict], list[dict]]:
    """(changed, unchanged): whether the two saved runs differ at hit@3."""
    hits = [{r["question"]: r["hit"]["3"] for r in run} for run in (current, llamaindex)]
    changed, unchanged = [], []
    for q in questions:
        same = hits[0][q["question"]] == hits[1][q["question"]]
        (unchanged if same else changed).append(q)
    return changed, unchanged


def pick_questions(changed: list[dict], unchanged: list[dict], n: int = 12, seed: int = 8) -> list[dict]:
    """Every changed question, filled up to n with random unchanged ones, in random order."""
    rng = random.Random(seed)
    picked = changed + rng.sample(unchanged, min(max(n - len(changed), 0), len(unchanged)))
    rng.shuffle(picked)
    return picked


def blind_pairs(questions: list[dict], current: list[str], llamaindex: list[str],
                seed: int = 8) -> tuple[list[dict], list[dict]]:
    """(sheet, key). Each version is A for half of the questions, in random order."""
    current_is_a = [i % 2 == 0 for i in range(len(questions))]
    random.Random(seed).shuffle(current_is_a)
    sheet, key = [], []
    for q, cur, new, first in zip(questions, current, llamaindex, current_is_a, strict=True):
        a, b = (cur, new) if first else (new, cur)
        sheet.append({"question": q["question"], "reference": q["expected_answer"],
                      "A": a, "B": b, "grade_A": "", "grade_B": ""})
        key.append({"question": q["question"], "A": VERSIONS[not first], "B": VERSIONS[first]})
    return sheet, key


def answers() -> None:
    if SHEET.exists() and any(row["grade_A"] or row["grade_B"] for row in read_json(SHEET)):
        raise SystemExit(f"{SHEET} already has grades. Move it away to start again.")
    from scripts.evaluate import EVAL_SETS, load_eval_set
    changed, unchanged = [], []
    for name, files in EVAL_SETS.items():
        questions = [q for q in load_eval_set(files) if gradable(q)]
        runs = [read_json(OUT / RUNS[version].format(name)) for version in VERSIONS]
        for total, part in zip((changed, unchanged), split_by_hit(questions, *runs)):
            total += part
    picked = pick_questions(changed, unchanged)
    replies = {}
    for version in VERSIONS:
        pipeline = load_version(version)
        replies[version] = [pipeline.answer(q["question"]).answer for q in picked]
    sheet, key = blind_pairs(picked, replies["current"], replies["llamaindex"])
    for path, rows in ((SHEET, sheet), (KEY, key)):
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(picked)} questions, {len(changed)} of them with a different hit@3.")
    print(f"Grade {SHEET} ({', '.join(GRADES)}) without opening {KEY}.")


# --------------------------------------------------------------------------- score

def score_sheet(sheet: list[dict], key: list[dict]) -> dict:
    """{version: {grade: count}}. Raises ValueError on a missing or unknown grade."""
    if [row["question"] for row in sheet] != [k["question"] for k in key]:
        raise ValueError("the key doesn't belong to this sheet")
    totals = {version: dict.fromkeys(GRADES, 0) for version in VERSIONS}
    for row, k in zip(sheet, key):
        for side in ("A", "B"):
            grade = row[f"grade_{side}"]
            if grade not in GRADES:
                raise ValueError(f"grade_{side} of {row['question']!r} is {grade!r}, not one of {', '.join(GRADES)}")
            totals[k[side]][grade] += 1
    return totals


def score() -> None:
    for version, counts in score_sheet(read_json(SHEET), read_json(KEY)).items():
        print(f"{version:<12} " + "  ".join(f"{grade} {n}" for grade, n in counts.items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the current system with its LlamaIndex version.")
    commands = {"speed": speed, "answers": answers, "score": score}
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args(argv).command]()


if __name__ == "__main__":
    main()
