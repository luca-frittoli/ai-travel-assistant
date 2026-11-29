"""Tests for src.BM25Retriever: keyword search with the same interface as DenseRetriever.

    BM25Retriever(chunks)                     # tokenizes chunk["text"], builds BM25Okapi
    BM25Retriever.load(indexes_path)          # reads <indexes_path>/chunks.json
    .search(query, k=5, city=None) -> [(score, chunk), ...]   best first

Uses its own corpus instead of the shared `chunks` fixture: with only 4 chunks,
BM25's IDF is 0 for any word in half of them, which makes tests fail for reasons
that have nothing to do with the retriever.
"""
import json

import pytest

from src.BM25Retriever import QUESTION_WORDS, BM25Retriever
from src.utils import tokenize


def make_chunk(chunk_id: str, section: str, body: str) -> dict:
    city = chunk_id.split("-")[0]
    return {"id": chunk_id, "city": city, "sections": [section], "text": f"{city}>{section}\n{body}"}


CORPUS = [
    make_chunk("Bilbao-005", "Get in", "Take Bizkaibus A3247 from the arrivals hall to the city. The ride costs €4.5."),
    make_chunk("Bilbao-011", "Get around", "The metro has two lines. The tram runs along the river."),
    make_chunk("Lisbon-013", "Get in", "The metro red line connects the airport to the city."),
    make_chunk("Lisbon-047", "Eat", "Try the magnificent pastéis de nata at any pastry shop in Belém."),
    make_chunk("Munich-024", "See", "The Frauenkirche and Peterskirche are in the old town."),
    make_chunk("Munich-030", "Drink", "Beer gardens and beer halls serve beer all day."),
    make_chunk("Zurich-012", "Get around", "Punch cards (Mehrfahrtkarten) give six rides for the price of five."),
    make_chunk("Copenhagen-020", "Get around", "Trains to Helsingør leave from Nørreport station."),
    make_chunk("Dublin-001", "Get in", "Local buses from the airport take up to one hour."),
]


@pytest.fixture
def bm25():
    return BM25Retriever(CORPUS)


def ids(results):
    return [chunk["id"] for _, chunk in results]


class TestResultShape:
    def test_returns_score_chunk_pairs_best_first(self, bm25):
        results = bm25.search("the city airport metro", k=3)
        assert len(results) == 3
        scores = [score for score, _ in results]
        assert scores == sorted(scores, reverse=True)
        assert all(isinstance(score, float) for score in scores)

    def test_returns_the_original_chunk_dicts(self, bm25):
        # The pipeline and hit_rate read id/city/sections/text from these.
        _, chunk = bm25.search("A3247", k=1)[0]
        assert chunk is CORPUS[0]


class TestRanking:
    def test_rare_code_ranks_its_chunk_first(self, bm25):
        assert ids(bm25.search("How much is the A3247 bus?", k=3))[0] == "Bilbao-005"

    def test_rare_word_beats_common_words(self, bm25):
        # "the" and "to" are in most chunks: IDF makes them count for almost nothing.
        assert ids(bm25.search("the price to the Mehrfahrtkarten", k=3))[0] == "Zurich-012"

    def test_query_without_accents_matches(self, bm25):
        # Needs the shared tokenizer on both sides.
        assert ids(bm25.search("pasteis de nata in Belem", k=3))[0] == "Lisbon-047"

    def test_query_with_uppercase_and_special_letters(self, bm25):
        assert ids(bm25.search("TRAINS TO HELSINGØR", k=3))[0] == "Copenhagen-020"

    def test_header_words_are_searchable(self, bm25):
        # The "Munich>Drink" header is part of the text, so city and section names count.
        assert ids(bm25.search("Munich drink", k=1)) == ["Munich-030"]


class TestNoMatch:
    def test_only_chunks_that_share_a_word_are_returned(self, bm25):
        # A design choice: zero-score chunks are noise, and they'd get a rank (and
        # points) in rank fusion later. So fewer than k results is fine.
        assert ids(bm25.search("A3247", k=5)) == ["Bilbao-005"]

    @pytest.mark.parametrize("query", ["xyzzy plugh", "", "?!"])
    def test_query_with_no_known_words_returns_nothing(self, bm25, query):
        assert bm25.search(query, k=3) == []


class TestCityFilter:
    def test_returns_only_that_city(self, bm25):
        results = bm25.search("metro", k=5, city="Lisbon")
        assert ids(results) == ["Lisbon-013"]

    def test_city_is_case_insensitive(self, bm25):
        assert ids(bm25.search("metro", k=5, city="lisbon")) == ["Lisbon-013"]

    def test_scores_are_the_same_with_and_without_the_filter(self, bm25):
        # Score the whole corpus, then filter: IDF must not depend on the city filter.
        unfiltered = dict((c["id"], s) for s, c in bm25.search("metro airport", k=9))
        filtered = dict((c["id"], s) for s, c in bm25.search("metro airport", k=9, city="Lisbon"))
        assert filtered == {"Lisbon-013": pytest.approx(unfiltered["Lisbon-013"])}

    def test_known_city_with_no_matching_words_returns_nothing(self, bm25):
        # Lisbon has chunks, none of them say "xyzzy": that's an empty result, not an error.
        assert bm25.search("xyzzy", k=3, city="Lisbon") == []

    def test_unknown_city_raises(self, bm25):
        # Same behaviour as DenseRetriever.search.
        with pytest.raises(ValueError):
            bm25.search("metro", k=3, city="Atlantis")


class TestLoad:
    def test_load_reads_chunks_json(self, tmp_path):
        index = tmp_path / "idx"
        index.mkdir()
        (index / "chunks.json").write_text(json.dumps(CORPUS, ensure_ascii=False), encoding="utf-8")
        loaded = BM25Retriever.load(str(index))
        assert ids(loaded.search("A3247", k=1)) == ["Bilbao-005"]


class TestOptions:
    def test_default_epsilon_is_rank_bm25s(self, bm25):
        assert bm25.bm25.epsilon == 0.25

    def test_epsilon_zero_removes_the_floor(self):
        # "the" is in more than half the chunks: floored IDF by default, 0 with epsilon=0.
        assert BM25Retriever(CORPUS).bm25.idf["the"] > 0
        assert BM25Retriever(CORPUS, epsilon=0).bm25.idf["the"] == 0

    def test_query_stopwords_are_dropped_from_queries(self):
        plain = BM25Retriever(CORPUS)
        no_the = BM25Retriever(CORPUS, query_stopwords=frozenset({"the"}))
        # Only "the" matches Munich-024: it scores without the stopword, not with it.
        assert "Munich-024" in ids(plain.search("the", k=9))
        assert no_the.search("the", k=9) == []

    def test_query_stopwords_dont_change_chunk_scores(self):
        # Chunks are indexed in full: dropping "the" from queries keeps A3247's score.
        plain = BM25Retriever(CORPUS).search("A3247", k=1)
        no_the = BM25Retriever(CORPUS, query_stopwords=frozenset({"the"})).search("A3247", k=1)
        assert plain == no_the

    def test_load_passes_options(self, tmp_path):
        index = tmp_path / "idx"
        index.mkdir()
        (index / "chunks.json").write_text(json.dumps(CORPUS, ensure_ascii=False), encoding="utf-8")
        loaded = BM25Retriever.load(str(index), epsilon=0, query_stopwords=frozenset({"the"}))
        assert loaded.bm25.epsilon == 0
        assert loaded.query_stopwords == {"the"}

    def test_question_words_are_tokens(self):
        # They're compared with tokenize() output, so they must be casefolded tokens.
        assert all(tokenize(w) == [w] for w in QUESTION_WORDS)
