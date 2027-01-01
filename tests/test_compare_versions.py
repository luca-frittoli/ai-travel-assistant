"""Tests for scripts.compare_versions: picking questions, blind grading and scoring."""
import json

import pytest

import scripts.compare_versions as compare
from scripts.compare_versions import blind_pairs, gradable, pick_questions, score_sheet, split_by_hit


def questions(prefix, n):
    return [{"question": f"{prefix}{i}?", "expected_answer": f"ref {prefix}{i}", "section": "See"} for i in range(n)]


class TestPickQuestions:
    def test_keeps_every_changed_question_and_fills_up(self):
        changed, unchanged = questions("c", 3), questions("u", 30)
        picked = pick_questions(changed, unchanged)
        assert len(picked) == 12 == len({q["question"] for q in picked})
        assert all(q in picked for q in changed)
        assert all(q in changed + unchanged for q in picked)

    def test_same_list_each_time(self):
        changed, unchanged = questions("c", 3), questions("u", 30)
        assert pick_questions(changed, unchanged) == pick_questions(changed, unchanged)
        assert pick_questions(changed, unchanged) != pick_questions(changed, unchanged, seed=9)

    def test_changed_questions_are_not_all_first(self):
        # the order would tell the grader which ones changed
        changed = questions("c", 3)
        assert pick_questions(changed, questions("u", 30))[:3] != changed

    def test_more_changed_than_n_keeps_them_all(self):
        assert len(pick_questions(questions("c", 5), questions("u", 5), n=4)) == 5


def test_only_questions_answered_from_the_guide_are_gradable():
    normal = questions("q", 1)[0]
    assert gradable(normal)
    assert not gradable({**normal, "section": None})       # not in the guides
    assert not gradable({**normal, "needs_city": True})    # both versions ask for the city


def test_split_by_hit_compares_hit_at_3():
    qs = questions("q", 3)
    def run(hits):
        return [{"question": q["question"], "hit": {"3": hit, "10": True}} for q, hit in zip(qs, hits)]
    changed, unchanged = split_by_hit(qs, run([True, False, True]), run([True, True, False]))
    assert (changed, unchanged) == (qs[1:], qs[:1])


class TestBlindPairs:
    def pairs(self, n=12):
        qs = questions("q", n)
        return qs, *blind_pairs(qs, [f"cur {i}" for i in range(n)], [f"new {i}" for i in range(n)])

    def test_sheet_rows_never_name_a_version(self):
        qs, sheet, _ = self.pairs()
        assert [(r["question"], r["reference"]) for r in sheet] == [(q["question"], q["expected_answer"]) for q in qs]
        for row in sheet:
            assert set(row) == {"question", "reference", "A", "B", "grade_A", "grade_B"}
            assert row["grade_A"] == row["grade_B"] == ""
        assert "current" not in json.dumps(sheet) and "llamaindex" not in json.dumps(sheet).lower()

    def test_key_maps_each_answer_to_its_version(self):
        _, sheet, key = self.pairs()
        for i, (row, k) in enumerate(zip(sheet, key, strict=True)):
            assert k["question"] == row["question"]
            assert {k["A"]: row["A"], k["B"]: row["B"]} == {"current": f"cur {i}", "llamaindex": f"new {i}"}

    def test_each_version_is_a_half_the_time(self):
        _, _, key = self.pairs()
        assert [k["A"] for k in key].count("current") == 6


class TestScore:
    SHEET = [{"question": "a?", "grade_A": "correct", "grade_B": "incorrect"},
             {"question": "b?", "grade_A": "partial", "grade_B": "correct"}]
    KEY = [{"question": "a?", "A": "current", "B": "llamaindex"},
           {"question": "b?", "A": "llamaindex", "B": "current"}]

    def test_totals_per_version(self):
        assert score_sheet(self.SHEET, self.KEY) == {
            "current": {"correct": 2, "partial": 0, "incorrect": 0},
            "llamaindex": {"correct": 0, "partial": 1, "incorrect": 1}}

    @pytest.mark.parametrize("grade", ["", "corect"])
    def test_missing_or_misspelled_grade_is_an_error(self, grade):
        with pytest.raises(ValueError, match="b\\?"):
            score_sheet([self.SHEET[0], {**self.SHEET[1], "grade_B": grade}], self.KEY)

    def test_key_from_another_sheet_is_an_error(self):
        with pytest.raises(ValueError, match="key"):
            score_sheet(self.SHEET, self.KEY[::-1])


def test_answers_never_overwrites_grades(tmp_path, monkeypatch):
    sheet = tmp_path / "blind_sheet.json"
    sheet.write_text(json.dumps([{"question": "a?", "grade_A": "correct", "grade_B": ""}]))
    monkeypatch.setattr(compare, "SHEET", sheet)
    with pytest.raises(SystemExit, match="grades"):
        compare.main(["answers"])
    assert "correct" in sheet.read_text()
