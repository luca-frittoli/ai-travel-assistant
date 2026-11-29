"""Tests for the pure helpers in scripts/evaluate.py (no Ollama, no indexes needed)."""
import json

from scripts.evaluate import EVAL_SET, hit_rates_at, hit_rates_by_category, judged_path, load_eval_set, run_stem


def write(tmp_path, name, questions):
    path = tmp_path / name
    path.write_text(json.dumps(questions), encoding="utf-8")
    return str(path)


class TestLoadEvalSet:
    def test_concatenates_files_in_order(self, tmp_path):
        a = write(tmp_path, "a.json", [{"question": "A1"}, {"question": "A2"}])
        b = write(tmp_path, "b.json", [{"question": "B1"}])
        assert [q["question"] for q in load_eval_set([a, b])] == ["A1", "A2", "B1"]

    def test_limit_applies_to_each_file(self, tmp_path):
        # --limit 1 is a quick smoke test: it should still touch every file.
        a = write(tmp_path, "a.json", [{"question": "A1"}, {"question": "A2"}])
        b = write(tmp_path, "b.json", [{"question": "B1"}, {"question": "B2"}])
        assert [q["question"] for q in load_eval_set([a, b], limit=1)] == ["A1", "B1"]


class TestJudgedPath:
    def test_includes_run_and_judge_model(self, tmp_path):
        assert judged_path("rag_sections_max_len_eval", "mistral-small", out=tmp_path) == \
            tmp_path / "judged_rag_sections_max_len_eval__mistral-small.json"

    def test_model_tag_is_filename_safe(self, tmp_path):
        assert judged_path("plain_eval", "qwen2.5:14b", out=tmp_path).name == "judged_plain_eval__qwen2.5-14b.json"


class TestRunStem:
    def test_full_set_has_no_limit_suffix(self):
        assert run_stem("rag_x") == f"rag_x_{EVAL_SET}"

    def test_limit_is_in_the_name(self):
        # a --limit run must not overwrite the full run's files
        assert run_stem("rag_x", limit=5) == f"rag_x_{EVAL_SET}_limit5"


class TestHitRatesByCategory:
    @staticmethod
    def chunk(city, section):
        return (0.5, {"id": f"{city}-x", "city": city, "sections": [section]})

    def test_hit_at_k_uses_only_the_top_k(self):
        q = {"city": "Lisbon", "section": "Eat"}
        miss, hit = self.chunk("Lisbon", "See"), self.chunk("Lisbon", "Eat")
        retrieved = [[miss, miss, miss, hit]]   # right chunk at rank 4
        assert hit_rates_at([q], retrieved) == {"3": 0.0, "10": 1.0}

    def test_groups_by_category_and_skips_unanswerable(self):
        questions = [
            {"city": "Lisbon", "section": "Eat", "category": "alias"},
            {"city": "Lisbon", "section": None, "category": "alias"},       # unanswerable: not counted
            {"city": "Milan", "section": "See", "category": "no_city"},
        ]
        retrieved = [[self.chunk("Lisbon", "Eat")], [], [self.chunk("Lisbon", "Eat")]]
        assert hit_rates_by_category(questions, retrieved) == {
            "alias": {"n": 1, "3": 1.0, "10": 1.0},
            "no_city": {"n": 1, "3": 0.0, "10": 0.0},
        }
