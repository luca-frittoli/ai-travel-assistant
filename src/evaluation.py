"""Stage 6: evaluation helpers (LLM-as-judge + retrieval hit rate).

These are stubs: the contracts are described in the docstrings and pinned down
by tests/test_evaluation.py. Implement them until `pytest tests/test_evaluation.py` passes.
"""

import json

from src.config import ASK_CITY

VERDICTS = ("correct", "partial", "incorrect")
UNANSWERABLE = "Not in the guide."


def _normalise_refusal(text: str) -> str:
    return text.strip().strip("'\"").strip().rstrip(".?").strip().casefold()


def is_refusal(answer: str) -> bool:
    """True if the answer is just UNANSWERABLE (ignoring case, spaces, quotes and the final period).

    Answers that refuse and then add anything else are not refusals here: the judge
    has to decide whether the extra text is a guess.
    """
    return _normalise_refusal(answer) == _normalise_refusal(UNANSWERABLE)


def is_ask_city(answer: str) -> bool:
    """True if the answer is just ASK_CITY (same normalisation as is_refusal)."""
    return _normalise_refusal(answer) == _normalise_refusal(ASK_CITY)


def parse_verdict(raw: str) -> dict:
    """Turn the judge's raw text into {"reasoning": str, "verdict": str}.

    - Accepts a bare JSON object, a JSON object inside ```json ... ``` fences,
      or a JSON object surrounded by extra prose.
    - "verdict" is normalised (strip + lowercase) and must be one of VERDICTS.
    - Missing "reasoning" becomes "".
    - Raises ValueError if no JSON object can be found or the verdict is invalid.
    """
    decoder = json.JSONDecoder()
    obj = None
    # Try every "{" in turn: prose before the JSON may itself contain braces.
    start = raw.find("{")
    while start != -1:
        try:
            candidate, _ = decoder.raw_decode(raw, start)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(candidate, dict) and "verdict" in candidate:
                obj = candidate
                break
        start = raw.find("{", start + 1)

    if obj is None:
        raise ValueError("no JSON object with a verdict found in judge output")

    verdict = obj["verdict"]
    if not isinstance(verdict, str) or verdict.strip().lower() not in VERDICTS:
        raise ValueError(f"verdict {verdict!r} is invalid")

    return {"reasoning": obj.get("reasoning", ""), "verdict": verdict.strip().lower()}


def is_hit(question: dict, retrieved: list[tuple[float, dict]]) -> bool | None:
    """True if any retrieved chunk has the question's city and section.

    `retrieved` is the output of DenseRetriever.search: [(score, chunk), ...].
    Returns None for unanswerable questions (question["section"] is None),
    since there is no "right" chunk to find.
    """
    if question["section"] is None:
        return None
    for _, chunk in retrieved:
        if question["city"] == chunk["city"] and question["section"] in chunk["sections"]:
            return True
    return False


def hit_rate(questions: list[dict], retrieved_per_question: list[list[tuple[float, dict]]]) -> float:
    """Fraction of answerable questions with a hit (unanswerable ones are skipped).

    Raises ValueError if the two lists have different lengths, or if there is
    no answerable question.
    """
    if len(questions) != len(retrieved_per_question):
        raise ValueError(f"{len(questions)} questions and {len(retrieved_per_question)} retrieval results")

    answerable_questions = []
    retrieved_per_answerable_question = []
    for q, r in zip(questions, retrieved_per_question):
        if q["section"] is not None:
            answerable_questions.append(q)
            retrieved_per_answerable_question.append(r)

    if len(answerable_questions) == 0:
        raise ValueError(f"{len(answerable_questions)} answerable questions")

    hits = [q for q, r in zip(answerable_questions, retrieved_per_answerable_question) if is_hit(q, r)]

    return len(hits) / len(answerable_questions)


def judge_answers(caller, answers: list[dict]) -> list[dict]:
    """Ask the judge to grade every answer.

    `answers` items have "question", "expected_answer", "model_answer" (the
    format written by plain_llm_test / retrieved_chunks_test). `caller` is an
    LLMCaller (anything with a .judge(question, expected_answer, system_answer) method).

    Exact refusals (is_refusal) are graded by rule without calling the judge:
    "correct" if the question is unanswerable, "incorrect" otherwise. So is asking for
    the city: "correct" only when the expected answer is ASK_CITY, and any other answer
    to an ASK_CITY question is "incorrect".

    Returns new dicts (inputs are not mutated) with all original keys plus
    "verdict" and "reasoning". If the judge output can't be parsed, the judge is
    asked once more; if that fails too, the verdict is "error" and "reasoning"
    holds the last raw judge output, so you can inspect it.
    """
    judgements = []
    for answer in answers:
        city_expected, city_asked = answer["expected_answer"] == ASK_CITY, is_ask_city(answer["model_answer"])
        if city_expected or city_asked:
            # Asking for the city is right only when the run didn't know a city it needed.
            judgement = {"verdict": "correct" if city_expected and city_asked else "incorrect",
                         "reasoning": "[rule] " + ("asked for the city" if city_asked else "answered without knowing the city")
                                      + (" when needed" if city_expected else " when not needed")}
            judgements.append({**answer, **judgement})
            continue
        if is_refusal(answer["model_answer"]):
            # Graded by rule: mistral-small marked refusals on answerable questions
            # "correct", because the refusal text equals the unanswerable reference.
            answerable = answer["expected_answer"] != UNANSWERABLE
            judgement = {
                "verdict": "incorrect" if answerable else "correct",
                "reasoning": "[rule] refusal on an " + ("answerable" if answerable else "unanswerable") + " question",
            }
            judgements.append({**answer, **judgement})
            continue
        for _attempt in range(2):
            raw = caller.judge(answer["question"], answer["expected_answer"], answer["model_answer"])
            try:
                judgement = parse_verdict(raw)
                break
            except ValueError:
                judgement = {"verdict": "error", "reasoning": raw}
        judgements.append({**answer, "verdict": judgement["verdict"], "reasoning": judgement["reasoning"]})
    return judgements


def summarize_verdicts(judged: list[dict]) -> dict:
    """Aggregate judged answers.

    Returns:
        {"n": total items,
         "correct": int, "partial": int, "incorrect": int, "error": int,
         "accuracy": correct / n,
         "score": (correct + 0.5 * partial) / n}
    "error" items count as incorrect (they stay in the denominator, scoring 0), so a
    judge failure can never make a run look better. accuracy and score are None when n == 0.
    """
    aggregated_judgements = {
        "n": 0,
        "correct": 0,
        "partial": 0,
        "incorrect": 0,
        "error": 0,
    }
    for judgement in judged:
        aggregated_judgements["n"] += 1
        aggregated_judgements[judgement["verdict"]] += 1

    correct = aggregated_judgements["correct"]
    partial = aggregated_judgements["partial"]
    n = aggregated_judgements["n"]

    aggregated_judgements["accuracy"] = correct / n if n > 0 else None
    aggregated_judgements["score"] = (correct + 0.5 * partial) / n if n > 0 else None

    return aggregated_judgements


def judge_agreement(judged: list[dict], labels: list[dict]) -> dict:
    """How often the judge matches hand-labelled verdicts.

    Items are matched on (question, model_answer), so labels only apply to the exact
    answer text that was hand-graded (re-judging with --judge-only keeps it; regenerating
    answers doesn't). Labels with "verdict": null are not graded yet and are skipped. Returns {"n": matched items, "agree": int, "rate": agree / n or None}.
    """
    by_answer = {(lab["question"], lab["model_answer"]): lab["verdict"] for lab in labels
                 if lab["verdict"] is not None}   # null = queued for grading, not graded yet
    matched = [(item["verdict"], by_answer[(item["question"], item["model_answer"])])
               for item in judged if (item["question"], item["model_answer"]) in by_answer]
    agree = sum(judge_verdict == hand_verdict for judge_verdict, hand_verdict in matched)
    return {"n": len(matched), "agree": agree, "rate": agree / len(matched) if matched else None}
