"""Compare two retrieval-only runs: which questions did a change fix or break?

    python -m scripts.compare_retrieval BASE.json NEW.json          # hit@3
    python -m scripts.compare_retrieval BASE.json NEW.json --k 10

Both files are out/retrieved_*.json from scripts.evaluate --retrieval-only, on the same
question set. Fixed: a miss in BASE and a hit in NEW; broken: the opposite. If NEW was run
with --rewrite, the rewrite of each fixed or broken question is printed too.
"""
import argparse
import json
from pathlib import Path


def compare_hits(base: list[dict], new: list[dict], k: int = 3) -> dict:
    """{"n": answerable questions, "fixed": [questions], "broken": [questions]}, matched by question."""
    base_hits = {r["question"]: r["hit"][str(k)] for r in base}
    new_hits = {r["question"]: r["hit"][str(k)] for r in new}
    if base_hits.keys() != new_hits.keys():
        raise ValueError(f"the two runs don't hold the same questions "
                         f"({len(base_hits.keys() ^ new_hits.keys())} are in only one of them)")
    answerable = [q for q, hit in base_hits.items() if hit is not None]
    return {
        "n": len(answerable),
        "fixed": [q for q in answerable if new_hits[q] and not base_hits[q]],
        "broken": [q for q in answerable if base_hits[q] and not new_hits[q]],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Questions fixed and broken between two retrieval-only runs.")
    parser.add_argument("base", type=Path, metavar="BASE.json")
    parser.add_argument("new", type=Path, metavar="NEW.json")
    parser.add_argument("--k", type=int, choices=(3, 10), default=3, help="hit@k to compare (default 3)")
    args = parser.parse_args(argv)

    base, new = (json.loads(path.read_text(encoding="utf-8")) for path in (args.base, args.new))
    result = compare_hits(base, new, args.k)
    base_count, new_count = (sum(bool(r["hit"][str(args.k)]) for r in run) for run in (base, new))
    print(f"hit@{args.k}: {base_count}/{result['n']} -> {new_count}/{result['n']}"
          f"  (fixed {len(result['fixed'])}, broken {len(result['broken'])})")

    records = {r["question"]: r for r in new}
    for label in ("fixed", "broken"):
        for question in result[label]:
            print(f"\n{label}: {question}")
            if "rewrite" in records[question]:   # only runs with --rewrite have it
                rewrite = records[question]["rewrite"]
                print("  no rewrite" if rewrite is None
                      else f"  rewrite: {rewrite['query']!r}, city: {rewrite['city'] or 'unknown'}")


if __name__ == "__main__":
    main()
