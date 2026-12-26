"""Tests for stage 6 (src/evaluation.py). These describe the behaviour to implement."""
import copy

import pytest

from src.config import ASK_CITY

from src.evaluation import (
    UNANSWERABLE,
    VERDICTS,
    hit_rate,
    is_hit,
    cites_chunk_id,
    is_refusal,
    judge_agreement,
    judge_answers,
    parse_verdict,
    summarize_verdicts,
)


# --------------------------------------------------------------------------- parse_verdict

class TestParseVerdict:
    def test_plain_json(self):
        assert parse_verdict('{"reasoning": "matches", "verdict": "correct"}') == {
            "reasoning": "matches", "verdict": "correct"}

    def test_json_in_code_fence(self):
        raw = '```json\n{"reasoning": "half", "verdict": "partial"}\n```'
        assert parse_verdict(raw)["verdict"] == "partial"

    def test_json_surrounded_by_prose(self):
        raw = 'Here is my evaluation:\n{"reasoning": "wrong", "verdict": "incorrect"}\nHope it helps!'
        assert parse_verdict(raw)["verdict"] == "incorrect"

    def test_verdict_is_normalised(self):
        assert parse_verdict('{"reasoning": "", "verdict": "  Correct "}')["verdict"] == "correct"

    def test_braces_inside_reasoning(self):
        raw = '{"reasoning": "the answer {mostly} matches", "verdict": "partial"}'
        assert parse_verdict(raw) == {"reasoning": "the answer {mostly} matches", "verdict": "partial"}

    def test_missing_reasoning_defaults_to_empty(self):
        assert parse_verdict('{"verdict": "correct"}') == {"reasoning": "", "verdict": "correct"}

    @pytest.mark.parametrize("raw", [
        "",
        "The answer is correct.",
        '{"reasoning": "x", "verdict": "mostly right"}',
        '{"reasoning": "x"}',
        '{"reasoning": "x", "verdict": "correct"',  # truncated
    ])
    def test_invalid_output_raises(self, raw):
        with pytest.raises(ValueError):
            parse_verdict(raw)

    def test_verdicts_constant(self):
        assert set(VERDICTS) == {"correct", "partial", "incorrect"}


# --------------------------------------------------------------------------- is_hit / hit_rate

def chunk(city, *sections):
    return {"id": f"{city}-x", "city": city, "sections": list(sections), "text": ""}


Q_LISBON_GET_IN = {"question": "q", "expected_answer": "a", "city": "Lisbon", "section": "Get in"}
Q_UNANSWERABLE = {"question": "q", "expected_answer": UNANSWERABLE, "city": "Bilbao", "section": None}


class TestIsHit:
    def test_hit_when_city_and_section_match(self):
        retrieved = [(0.9, chunk("Lisbon", "Eat")), (0.8, chunk("Lisbon", "Get in"))]
        assert is_hit(Q_LISBON_GET_IN, retrieved) is True

    def test_section_from_other_city_is_not_a_hit(self):
        assert is_hit(Q_LISBON_GET_IN, [(0.9, chunk("Dublin", "Get in"))]) is False

    def test_right_city_wrong_section_is_not_a_hit(self):
        assert is_hit(Q_LISBON_GET_IN, [(0.9, chunk("Lisbon", "Eat"))]) is False

    def test_chunk_spanning_several_sections(self):
        # fixed-size chunks can span sections
        assert is_hit(Q_LISBON_GET_IN, [(0.9, chunk("Lisbon", "Understand", "Get in"))]) is True

    def test_empty_retrieval(self):
        assert is_hit(Q_LISBON_GET_IN, []) is False

    def test_unanswerable_returns_none(self):
        assert is_hit(Q_UNANSWERABLE, [(0.9, chunk("Bilbao", "Do"))]) is None


class TestHitRate:
    def test_skips_unanswerable(self):
        questions = [Q_LISBON_GET_IN, Q_UNANSWERABLE, Q_LISBON_GET_IN]
        retrieved = [
            [(0.9, chunk("Lisbon", "Get in"))],
            [(0.9, chunk("Bilbao", "Do"))],
            [(0.9, chunk("Lisbon", "Eat"))],
        ]
        assert hit_rate(questions, retrieved) == pytest.approx(0.5)

    def test_returns_float(self):
        assert isinstance(hit_rate([Q_LISBON_GET_IN], [[(0.9, chunk("Lisbon", "Get in"))]]), float)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            hit_rate([Q_LISBON_GET_IN], [])

    def test_only_unanswerable_raises(self):
        with pytest.raises(ValueError):
            hit_rate([Q_UNANSWERABLE], [[]])


# --------------------------------------------------------------------------- judge_answers

class ScriptedJudge:
    """Fake LLMCaller whose .judge returns pre-set outputs in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def judge(self, question, expected_answer, system_answer):
        self.calls.append((question, expected_answer, system_answer))
        return self.outputs.pop(0)


ANSWERS = [
    {"question": "Q1", "expected_answer": "R1", "model_answer": "A1"},
    {"question": "Q2", "expected_answer": "R2", "model_answer": "A2"},
]


class TestJudgeAnswers:
    def test_calls_judge_with_each_triple(self):
        judge = ScriptedJudge(['{"reasoning": "", "verdict": "correct"}'] * 2)
        judge_answers(judge, ANSWERS)
        assert judge.calls == [("Q1", "R1", "A1"), ("Q2", "R2", "A2")]

    def test_adds_verdict_and_reasoning_keeping_original_keys(self):
        judge = ScriptedJudge([
            '{"reasoning": "good", "verdict": "correct"}',
            '{"reasoning": "bad", "verdict": "incorrect"}',
        ])
        out = judge_answers(judge, ANSWERS)
        assert out[0] == {**ANSWERS[0], "verdict": "correct", "reasoning": "good"}
        assert out[1] == {**ANSWERS[1], "verdict": "incorrect", "reasoning": "bad"}

    def test_does_not_mutate_input(self):
        before = copy.deepcopy(ANSWERS)
        judge_answers(ScriptedJudge(['{"verdict": "correct"}'] * 2), ANSWERS)
        assert ANSWERS == before

    def test_unparseable_output_is_retried_once(self):
        judge = ScriptedJudge([
            "I think it's fine", '{"reasoning": "ok", "verdict": "correct"}',
            '{"reasoning": "", "verdict": "partial"}',
        ])
        out = judge_answers(judge, ANSWERS)
        assert [o["verdict"] for o in out] == ["correct", "partial"]
        assert len(judge.calls) == 3

    def test_unparseable_twice_becomes_error(self):
        judge = ScriptedJudge(["I think it's fine", "still prose", '{"reasoning": "", "verdict": "partial"}'])
        out = judge_answers(judge, ANSWERS)
        assert out[0]["verdict"] == "error"
        assert out[0]["reasoning"] == "still prose"
        assert out[1]["verdict"] == "partial"

    def test_empty_list(self):
        assert judge_answers(ScriptedJudge([]), []) == []

    def test_refusal_on_answerable_question_is_incorrect_without_calling_judge(self):
        # mistral-small graded these "correct" because the refusal equals the
        # reference of unanswerable questions (2026-11-29 hard-set audit).
        judge = ScriptedJudge([])
        answers = [{"question": "Q", "expected_answer": "R", "model_answer": UNANSWERABLE}]
        out = judge_answers(judge, answers)
        assert out[0]["verdict"] == "incorrect"
        assert judge.calls == []

    def test_refusal_on_unanswerable_question_is_correct_without_calling_judge(self):
        judge = ScriptedJudge([])
        answers = [{"question": "Q", "expected_answer": UNANSWERABLE, "model_answer": " not in the guide "}]
        out = judge_answers(judge, answers)
        assert out[0]["verdict"] == "correct"
        assert judge.calls == []

    def test_refusal_with_extra_text_goes_to_judge(self):
        judge = ScriptedJudge(['{"reasoning": "guessed", "verdict": "incorrect"}'])
        answers = [{"question": "Q", "expected_answer": UNANSWERABLE,
                    "model_answer": "Not in the guide. But it is probably 10 euros."}]
        out = judge_answers(judge, answers)
        assert out[0]["verdict"] == "incorrect"
        assert len(judge.calls) == 1


    def test_asking_for_the_city_is_correct_when_expected(self):
        judge = ScriptedJudge([])
        answers = [{"question": "Q here?", "expected_answer": ASK_CITY, "model_answer": ASK_CITY}]
        assert judge_answers(judge, answers)[0]["verdict"] == "correct"
        assert judge.calls == []

    def test_answering_when_the_city_was_needed_is_incorrect(self):
        # Even a right guess: the system didn't know the city, so it should have asked.
        judge = ScriptedJudge([])
        answers = [{"question": "Q here?", "expected_answer": ASK_CITY, "model_answer": "30 kr."}]
        assert judge_answers(judge, answers)[0]["verdict"] == "incorrect"
        assert judge.calls == []

    def test_asking_for_the_city_when_not_needed_is_incorrect(self):
        judge = ScriptedJudge([])
        answers = [{"question": "Q", "expected_answer": "R", "model_answer": ASK_CITY}]
        assert judge_answers(judge, answers)[0]["verdict"] == "incorrect"
        assert judge.calls == []


class TestIsRefusal:
    @pytest.mark.parametrize("answer", [UNANSWERABLE, "not in the guide", " Not in the guide. ",
                                        "'Not in the guide.'", '"Not in the guide."'])
    def test_exact_refusal_ignoring_case_space_quotes_and_period(self, answer):
        assert is_refusal(answer)

    @pytest.mark.parametrize("answer", ["Not in the guide. It costs 10 euros.",
                                        "The CAT takes 16 minutes.", ""])
    def test_anything_else_is_not_a_refusal(self, answer):
        assert not is_refusal(answer)

    # Reworded refusals seen in out/ and data/hand_labels.json: they say the information
    # is missing and nothing else.
    @pytest.mark.parametrize("answer", [
        "The answer is missing.",
        "This answer is missing.",
        "Answer is missing.",
        "The answer is missing from the provided chunks.",
        "The answer is not available in the given chunks.",
        "Missing information, chunks are not sufficient to answer this question.",
        "The guide excerpts do not mention a specific 24-hour public transport pass price.",
        "No, the guide excerpts do not mention the Zürich Card.",
        "There is no mention of a Bucherer store in the excerpts.",
        "No, it's not explicitly stated in the guide excerpts that you need to cover your "
        "shoulders and knees to visit the Duomo di Milano.",
        "It is not mentioned in the guide whether the museum opens on Mondays.",
    ])
    def test_paraphrased_refusal(self, answer):
        assert is_refusal(answer)

    # v6 answers name the guide section first; the lead-in adds nothing, so these are refusals.
    @pytest.mark.parametrize("answer", [
        "According to the guide's Pamplona section, no, there is no mention of Ernest "
        "Hemingway living in Pamplona.",
        "According to the guide's 'Pamplona>Understand' section, there is no information about surfing.",
        "According to the guide, the excerpts do not mention a 24-hour pass.",
        "According to the guide’s Eat section, not in the guide.",
    ])
    def test_refusal_after_a_section_lead_in(self, answer):
        assert is_refusal(answer)

    # Rewordings from the v7 answers: "state", "explicitly", "the guide (excerpt) does not", "No. ".
    @pytest.mark.parametrize("answer", [
        "No, the guide excerpts do not explicitly state that you need to cover your shoulders "
        "and knees to visit Milan's Duomo.",
        "No, the guide excerpts do not state that you need to cover your shoulders.",
        "No, the guide excerpt does not mention the ticket price for the Lisbon Oceanarium.",
        "No, the guide does not mention the ticket price for the Oceanarium.",
        "The guide does not explicitly mention the location of the famous skyscrapers in Milan.",
        "No. The guide does not mention the price of the Zürich Card.",
    ])
    def test_paraphrased_refusal_from_v7(self, answer):
        assert is_refusal(answer)

    # v7 answers that look like those but state a fact or go on after the refusal.
    @pytest.mark.parametrize("answer", [
        "No, the guide states that the Dublin Pass does not include entry to the Book of Kells "
        "at Trinity College.",
        "No, the guide does not mention a fixed taxi fare between Milan and Malpensa airport. "
        "It does mention fixed fee trips: Milan to Malpensa Airport €70.",
        "No. You can't carry a camera.",
    ])
    def test_v7_answers_with_content_are_not_refusals(self, answer):
        assert not is_refusal(answer)

    # A lead-in followed by an answer, or a refusal followed by more text, stays with the judge.
    @pytest.mark.parametrize("answer", [
        "According to the guide's Eat section, gelato costs €3.",
        "According to the guide's Do section, no, you can't swim in the canals.",
        "Not in the guide. According to the guide's 'Stay safe' section, pickpockets are common.",
    ])
    def test_section_lead_in_with_content_is_not_a_refusal(self, answer):
        assert not is_refusal(answer)

    # A refusal followed only by the chunks it looked at is still a refusal.
    @pytest.mark.parametrize("answer", [
        "Not in the guide. Milan-032: Milan>Do",
        "Not in the guide.\n\nChunks used: Milan-032: Milan>Do",
        "The answer is not available in the given chunks.\n\nchunks used:\n"
        "Bilbao-002: Bilbao>Understand>Tourist information\nBilbao-013: Bilbao>Get around>Cycling",
    ])
    def test_refusal_with_only_chunk_citations(self, answer):
        assert is_refusal(answer)

    # Real answers that say "no" or "not", and refusals followed by a guess, go to the judge.
    @pytest.mark.parametrize("answer", [
        "No, you will not find a cheap Ibis or Campanile hotel in Copenhagen.",
        "The Dublin Pass does not include entry to the Book of Kells.",
        "There is no Little Mermaid statue in Copenhagen.",
        "The guide excerpts do not mention prices, but a ticket costs about €3.",
        "The answer is missing. A day pass costs 10 euros.",
        "Milan-032: Milan>Do",
    ])
    def test_negative_answers_and_refusals_with_a_guess_are_not_refusals(self, answer):
        assert not is_refusal(answer)


class TestJudgeAnswersParaphrasedRefusal:
    def test_paraphrased_refusal_on_answerable_question_is_incorrect_without_judge(self):
        judge = ScriptedJudge([])
        answers = [{"question": "Can I go surfing in Bilbao?",
                    "expected_answer": "Not in Bilbao itself, but nearby Mundaka is a famous surf spot.",
                    "model_answer": "The answer is not available in the given chunks."}]
        assert judge_answers(judge, answers)[0]["verdict"] == "incorrect"
        assert judge.calls == []

    def test_paraphrased_refusal_on_unanswerable_question_is_correct_without_judge(self):
        judge = ScriptedJudge([])
        answers = [{"question": "Is there a Zürich Card?", "expected_answer": UNANSWERABLE,
                    "model_answer": "No, the guide excerpts do not mention the Zürich Card."}]
        assert judge_answers(judge, answers)[0]["verdict"] == "correct"
        assert judge.calls == []


# --------------------------------------------------------------------------- summarize_verdicts

def judged(*verdicts):
    return [{"verdict": v} for v in verdicts]


class TestSummarizeVerdicts:
    def test_counts_and_scores(self):
        s = summarize_verdicts(judged("correct", "correct", "partial", "incorrect"))
        assert s["n"] == 4
        assert (s["correct"], s["partial"], s["incorrect"], s["error"]) == (2, 1, 1, 0)
        assert s["accuracy"] == pytest.approx(2 / 4)
        assert s["score"] == pytest.approx((2 + 0.5) / 4)

    def test_errors_count_as_incorrect(self):
        # An unjudged answer must not flatter the run: it scores 0, like "incorrect".
        s = summarize_verdicts(judged("correct", "error", "incorrect"))
        assert s["n"] == 3
        assert s["error"] == 1
        assert s["accuracy"] == pytest.approx(1 / 3)
        assert s["score"] == pytest.approx(1 / 3)

    def test_only_errors_scores_zero(self):
        s = summarize_verdicts(judged("error"))
        assert s["accuracy"] == 0 and s["score"] == 0

    def test_empty(self):
        s = summarize_verdicts([])
        assert s["n"] == 0 and s["accuracy"] is None


# --------------------------------------------------------------------------- judge_agreement

def labelled(question, answer, verdict):
    return {"question": question, "model_answer": answer, "verdict": verdict}


class TestJudgeAgreement:
    def test_compares_verdicts_on_matching_answers(self):
        judged_items = [labelled("Q1", "A1", "correct"), labelled("Q2", "A2", "partial")]
        labels = [labelled("Q1", "A1", "correct"), labelled("Q2", "A2", "incorrect")]
        assert judge_agreement(judged_items, labels) == {"n": 2, "agree": 1, "rate": 0.5}

    def test_ignores_answers_without_a_label(self):
        # Regenerated answers have different text, so old hand labels don't apply.
        judged_items = [labelled("Q1", "A1", "correct"), labelled("Q1", "new text", "correct")]
        labels = [labelled("Q1", "A1", "correct")]
        assert judge_agreement(judged_items, labels) == {"n": 1, "agree": 1, "rate": 1.0}

    def test_skips_labels_not_graded_yet(self):
        # hand_labels.json holds answers queued for grading with "verdict": null.
        judged_items = [labelled("Q1", "A1", "correct"), labelled("Q2", "A2", "correct")]
        labels = [labelled("Q1", "A1", "correct"), labelled("Q2", "A2", None)]
        assert judge_agreement(judged_items, labels) == {"n": 1, "agree": 1, "rate": 1.0}

    def test_no_overlap_gives_none_rate(self):
        assert judge_agreement([labelled("Q", "A", "correct")], []) == {"n": 0, "agree": 0, "rate": None}

    def test_error_verdict_disagrees(self):
        assert judge_agreement([labelled("Q", "A", "error")], [labelled("Q", "A", "incorrect")])["agree"] == 0


class TestCitesChunkId:
    @pytest.mark.parametrize("answer", [
        "No, according to Copenhagen-048: Copenhagen>Drink: \"Unless you come...\"",
        "Chunks used: Pamplona-000, Pamplona-008",
        "No, and quote Dublin-013-2: the Dublin Pass does not cover it.",
        "See San Sebastian-003 for details.",
    ])
    def test_answers_with_a_chunk_id(self, answer):
        assert cites_chunk_id(answer)

    @pytest.mark.parametrize("answer", [
        "According to the guide's Eat section, try banitsa.",
        "Take the A3247 bus, it runs every 15 minutes.",
        "Trams 12 and 15 go there; a ticket is 30 kr.",
        "The S-Bahn S1 and S8 take 40-50 minutes.",
    ])
    def test_answers_without_one(self, answer):
        assert not cites_chunk_id(answer)
