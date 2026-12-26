"""Tests for scripts/judge_check.py (no Ollama needed)."""
import json

import pytest

from scripts.judge_check import compare, load_done, pending, run, split_labels
from src.config import ASK_CITY


def label(question, verdict="correct", answer="An answer.", expected="Ref.", **extra):
    return {"question": question, "expected_answer": expected, "model_answer": answer, "verdict": verdict, **extra}


class FakeJudge:
    model_name = "fake"

    def __init__(self, replies=None, fail_after=None):
        self.calls, self.fail_after = [], fail_after

    def judge(self, question, expected_answer, system_answer, rules):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ConnectionError("Ollama stopped")
        self.calls.append((question, rules))
        return json.dumps({"reasoning": "r", "verdict": "correct" if rules == "NEW" else "partial"})


RULES = {"new": "NEW", "old": "OLD"}


class TestSplitLabels:
    def test_labels_with_a_prompt_version_were_used_for_tuning(self):
        held_out, tuning = split_labels([label("A"), label("B", prompt="v5")])
        assert [x["question"] for x in held_out] == ["A"]
        assert [x["question"] for x in tuning] == ["B"]

    def test_rule_graded_and_ungraded_labels_are_left_out(self):
        labels = [label("A", answer="Not in the guide."), label("B", answer=ASK_CITY),
                  label("C", expected=ASK_CITY), label("D", verdict=None)]
        assert split_labels(labels) == ([], [])


class TestRun:
    def test_judges_every_label_with_one_prompt_at_a_time(self, tmp_path):
        judge = FakeJudge()
        run(judge, [label("A"), label("B")], RULES, tmp_path / "p.jsonl")
        assert judge.calls == [("A", "NEW"), ("B", "NEW"), ("A", "OLD"), ("B", "OLD")]

    def test_resumes_after_an_interruption(self, tmp_path):
        path, labels = tmp_path / "p.jsonl", [label("A"), label("B")]
        with pytest.raises(ConnectionError):
            run(FakeJudge(fail_after=3), labels, RULES, path)
        judge = FakeJudge()
        run(judge, labels, RULES, path)
        assert judge.calls == [("B", "OLD")]

    def test_a_line_cut_short_is_judged_again(self, tmp_path):
        path, labels = tmp_path / "p.jsonl", [label("A")]
        run(FakeJudge(), labels, RULES, path)
        path.write_text(path.read_text(encoding="utf-8")[:-20], encoding="utf-8")
        judge = FakeJudge()
        run(judge, labels, RULES, path)
        assert judge.calls == [("A", "OLD")]
        assert pending("fake", labels, RULES, load_done(path)) == []

    def test_changed_rules_are_judged_again(self, tmp_path):
        path = tmp_path / "p.jsonl"
        run(FakeJudge(), [label("A")], RULES, path)
        judge = FakeJudge()
        run(judge, [label("A")], {"new": "NEWER", "old": "OLD"}, path)
        assert judge.calls == [("A", "NEWER")]


class TestCompare:
    def test_counts_agreement_on_answers_judged_with_both_prompts(self, tmp_path):
        path = tmp_path / "p.jsonl"
        labels = [label("A", "correct"), label("B", "partial"), label("C", "incorrect")]
        run(FakeJudge(), labels, RULES, path)
        result = compare("fake", labels + [label("not judged")], RULES, load_done(path))
        assert result == {"n": 3, "new": 1, "old": 1, "only_new": 1, "only_old": 1}
