"""Tests for scripts.compare_retrieval: which questions a change to retrieval fixed or broke."""
import json

import pytest

from scripts.compare_retrieval import compare_hits, main


def record(question, hit3, hit10=True, **extra):
    hit = {"3": None, "10": None} if hit3 is None else {"3": hit3, "10": hit10}
    return {"question": question, "city": "Sofia", "hit": hit, **extra}


class TestCompareHits:
    def test_lists_fixed_and_broken_questions(self):
        base = [record("fixed?", False), record("broken?", True), record("same?", True)]
        new = [record("fixed?", True), record("broken?", False), record("same?", True)]
        assert compare_hits(base, new) == {"n": 3, "fixed": ["fixed?"], "broken": ["broken?"]}

    def test_unanswerable_questions_are_left_out(self):
        base = [record("a?", True), record("not in the guide?", None)]
        assert compare_hits(base, base) == {"n": 1, "fixed": [], "broken": []}

    def test_matches_by_question_not_by_position(self):
        base = [record("a?", False), record("b?", True)]
        new = [record("b?", True), record("a?", True)]
        assert compare_hits(base, new)["fixed"] == ["a?"]

    def test_k_picks_the_cutoff(self):
        base, new = [record("a?", False, hit10=False)], [record("a?", False, hit10=True)]
        assert compare_hits(base, new)["fixed"] == []
        assert compare_hits(base, new, k=10)["fixed"] == ["a?"]

    @pytest.mark.parametrize("new", [
        [record("a?", True)],                          # one missing, e.g. a --limit run
        [record("a?", True), record("other?", True)],  # another set
    ])
    def test_different_questions_are_an_error(self, new):
        with pytest.raises(ValueError, match="same questions"):
            compare_hits([record("a?", True), record("b?", True)], new)


class TestMain:
    def test_prints_counts_and_the_rewrites_of_changed_questions(self, tmp_path, capsys):
        base, new = tmp_path / "base.json", tmp_path / "new.json"
        base.write_text(json.dumps([record("fixed?", False), record("broken?", True), record("same?", True)]))
        new.write_text(json.dumps([
            record("fixed?", True, rewrite={"city": "Sofia", "query": "good query"}),
            record("broken?", False, rewrite=None),
            record("same?", True, rewrite={"city": None, "query": "unchanged query"}),
        ]))
        main([str(base), str(new)])
        printed = capsys.readouterr().out
        assert "hit@3: 2/3 -> 2/3" in printed
        assert "fixed 1, broken 1" in printed
        assert "good query" in printed
        assert "no rewrite" in printed
        assert "unchanged query" not in printed
