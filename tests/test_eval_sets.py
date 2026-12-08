"""Sanity checks on the evaluation sets: a wrong label silently skews hit rate."""
import json
from collections import defaultdict
from pathlib import Path

import pytest

from src.config import CITIES
from src.evaluation import UNANSWERABLE
from src.utils import needs_city

ROOT = Path(__file__).parent.parent
EVAL_FILES = sorted((ROOT / "data").glob("sample_questions*.json"))
INDEX_CHUNKS = ROOT / "indexes" / "sections_max_len" / "chunks.json"
KEYS = {"question", "expected_answer", "city", "section"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sections_by_city():
    if not INDEX_CHUNKS.exists():
        pytest.skip("indexes/sections_max_len not built (run scripts.embedding)")
    out = defaultdict(set)
    for c in load(INDEX_CHUNKS):
        out[c["city"]].update(c["sections"])
    return out


@pytest.mark.parametrize("path", EVAL_FILES, ids=lambda p: p.name)
class TestEvalSet:
    def test_schema(self, path):
        for q in load(path):
            assert set(q) == KEYS, q
            assert q["question"].strip() and q["expected_answer"].strip(), q
            assert q["city"] in CITIES, q

    def test_unanswerable_iff_no_section(self, path):
        for q in load(path):
            assert (q["section"] is None) == (q["expected_answer"] == UNANSWERABLE), q

    def test_no_duplicate_questions(self, path):
        questions = [q["question"].strip().lower() for q in load(path)]
        assert len(questions) == len(set(questions))

    def test_sections_exist_in_index(self, path, sections_by_city):
        for q in load(path):
            if q["section"] is not None:
                assert q["section"] in sections_by_city[q["city"]], q


ALL_QUESTION_FILES = sorted((ROOT / "data").glob("*questions*.json"))


@pytest.mark.parametrize("path", ALL_QUESTION_FILES, ids=lambda p: p.name)
def test_needs_city_labels_match_the_rule(path):
    # "needs_city": true marks questions that can't be answered without knowing the
    # city ("here", "in town"). A run that doesn't know the city should ask for it.
    for q in load(path):
        assert q.get("needs_city", False) == needs_city(q["question"]), q["question"]
