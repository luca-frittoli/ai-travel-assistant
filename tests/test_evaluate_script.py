"""Tests for the pure helpers in scripts/evaluate.py (no Ollama, no indexes needed)."""
import json

import pytest

from scripts.evaluate import (
    attach_rewrites, EVAL_SET, generate, hit_rates_at, hit_rates_by_category, judged_path,
    LLAMAINDEX_SYSTEMS, load_eval_set, main, reference_answer, retrieval_records, retriever_config, rewrite_config,
    run_stem, summarize_split, SYSTEM_NAMES,
)
from src.BM25Retriever import BM25Retriever
from src.config import ASK_CITY, DEFAULT_EMBEDDING, RULE_VERSIONS
from src.HybridRetriever import HybridRetriever
from src.QueryRewriter import QueryRewriter, Rewrite
from src.RerankingRetriever import RerankingRetriever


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


class TestSystems:
    def test_every_retriever_with_every_city_mode(self):
        assert SYSTEM_NAMES == [
            "dense", "dense_city_oracle", "dense_city_detect",
            "bm25", "bm25_city_oracle", "bm25_city_detect",
            "hybrid", "hybrid_city_oracle", "hybrid_city_detect",
            "hybrid_rerank", "hybrid_rerank_city_oracle", "hybrid_rerank_city_detect",
        ]

    def test_llamaindex_is_opt_in(self):
        assert LLAMAINDEX_SYSTEMS == ["llamaindex_city_detect"]
        assert "llamaindex_city_detect" not in SYSTEM_NAMES


class TestRetrieverConfig:
    CHUNKS = [{"id": f"Lisbon-00{i}", "city": "Lisbon", "sections": ["See"], "text": f"word{i} metro"}
              for i in range(3)]

    def test_dense_logs_the_embedding_and_no_bm25_settings(self):
        config = retriever_config("dense", object())
        assert config == {"retriever": "dense", "chunking": "sections_max_len", "embedding": DEFAULT_EMBEDDING}

    def test_bm25_logs_its_settings_and_no_embedding(self):
        config = retriever_config("bm25", BM25Retriever(self.CHUNKS))
        assert config["embedding"] is None
        assert config["bm25"] == {"k1": 1.5, "b": 0.75, "epsilon": 0.25, "query_stopwords": []}

    def test_hybrid_logs_both_and_the_fusion_settings(self):
        hybrid = HybridRetriever(dense=object(), bm25=BM25Retriever(self.CHUNKS), n_candidates=15)
        config = retriever_config("hybrid", hybrid)
        assert config["embedding"] == DEFAULT_EMBEDDING
        assert config["bm25"]["epsilon"] == 0.25
        assert config["n_candidates"] == 15
        assert config["k_rrf"] == 60

    def test_logs_tuning_settings(self):
        bm25 = BM25Retriever(self.CHUNKS, epsilon=0, query_stopwords=frozenset({"how", "what"}))
        config = retriever_config("hybrid", HybridRetriever(object(), bm25, k_rrf=10, bm25_weight=1.5))
        assert config["bm25"]["epsilon"] == 0
        assert config["bm25"]["query_stopwords"] == ["how", "what"]
        assert (config["k_rrf"], config["bm25_weight"]) == (10, 1.5)

    def test_hybrid_rerank_logs_the_hybrid_settings_and_the_reranker(self):
        class FakeReranker:
            model_name = "some/cross-encoder"

        hybrid = HybridRetriever(object(), BM25Retriever(self.CHUNKS), n_candidates=15, k_rrf=10)
        config = retriever_config("hybrid_rerank", RerankingRetriever(hybrid, FakeReranker(), n_candidates=30))
        assert config["retriever"] == "hybrid_rerank"
        assert config["embedding"] == DEFAULT_EMBEDDING
        assert config["bm25"]["epsilon"] == 0.25
        assert (config["n_candidates"], config["k_rrf"]) == (15, 10)   # the hybrid's, per retriever
        assert config["reranker"] == "some/cross-encoder"
        assert config["rerank_candidates"] == 30                       # chunks the reranker scores

    def test_llamaindex_logs_versions_and_fusion(self):
        config = retriever_config("llamaindex", object())
        assert config["retriever"] == "llamaindex"
        assert config["embedding"] == DEFAULT_EMBEDDING
        assert config["fusion"] == "builtin"
        assert set(config["versions"]) == {"llama-index-core", "llama-index-retrievers-bm25"}

    def test_llamaindex_with_the_projects_fusion(self):
        config = retriever_config("llamaindex", HybridRetriever(object(), object(), k_rrf=10))
        assert config["fusion"] == "rrf_k10"

    def test_other_retrievers_log_no_reranker(self):
        config = retriever_config("hybrid", HybridRetriever(object(), BM25Retriever(self.CHUNKS)))
        assert "reranker" not in config

    def test_hybrid_rerank_logs_the_fusion_settings(self):
        class FakeReranker:
            model_name = "some/cross-encoder"

        hybrid = HybridRetriever(object(), BM25Retriever(self.CHUNKS))
        replace = retriever_config("hybrid_rerank", RerankingRetriever(hybrid, FakeReranker()))
        fused = retriever_config("hybrid_rerank", RerankingRetriever(hybrid, FakeReranker(), fuse=True,
                                                                     k_rrf=10, rerank_weight=2.0))
        assert replace["rerank_fuse"] is False
        assert (fused["rerank_fuse"], fused["rerank_k_rrf"], fused["rerank_weight"]) == (True, 10, 2.0)


class TestReferenceAnswer:
    Q = {"question": "Can I drink a beer on the metro here?", "expected_answer": "Mostly no.", "needs_city": True}

    def test_needs_city_and_city_unknown_expects_asking(self):
        assert reference_answer(self.Q, city_used=None) == ASK_CITY

    def test_needs_city_but_city_known_expects_the_guide_answer(self):
        # _city_oracle runs: the city comes from outside, like a session would give it.
        assert reference_answer(self.Q, city_used="Copenhagen") == "Mostly no."

    def test_other_questions_keep_their_answer(self):
        q = {"question": "Is there beer in Munich?", "expected_answer": "Yes."}
        assert reference_answer(q, city_used=None) == "Yes."


class TestGenerate:
    QUESTION = {"question": "Q?", "expected_answer": "A.", "city": "Milan", "section": "Do"}

    def test_logs_the_retrieved_chunk_ids_with_each_answer(self):
        # Evaluation reads the chunks from here, so answers don't need to cite ids.
        retrieved = [(0.9, {"id": "Milan-032"}), (0.5, {"id": "Milan-001-2"})]
        answers, _ = generate(lambda q: ("An answer.", retrieved, "Milan"), [self.QUESTION])
        assert answers[0]["retrieved_ids"] == ["Milan-032", "Milan-001-2"]

    def test_no_ids_for_systems_without_retrieval(self):
        answers, retrieved = generate(lambda q: ("An answer.", None, None), [self.QUESTION])
        assert answers[0]["retrieved_ids"] is None
        assert retrieved is None


class TestRuleVersions:
    def test_v5_sends_ids_and_v6_does_not(self):
        assert RULE_VERSIONS["v5"]["excerpt_ids"] is True
        assert RULE_VERSIONS["v6"]["excerpt_ids"] is False

    def test_v6_no_longer_asks_to_quote(self):
        assert "quote" not in RULE_VERSIONS["v6"]["question_rules"].lower()

    def test_v7_is_v6_without_the_section_line(self):
        v6 = RULE_VERSIONS["v6"]["question_rules"].splitlines()
        v7 = RULE_VERSIONS["v7"]["question_rules"].splitlines()
        assert [line for line in v6 if "section" not in line.lower()] == v7
        assert RULE_VERSIONS["v7"]["excerpt_ids"] is False


class TestSummarizeSplit:
    def test_logs_the_share_of_answers_citing_chunk_ids(self):
        judged = [{"verdict": "correct", "model_answer": "According to Milan-032: Milan>Do, yes."},
                  {"verdict": "correct", "model_answer": "Yes, see the guide's Do section."},
                  {"verdict": "incorrect", "model_answer": None}]
        assert summarize_split(judged)["cites_chunk_ids"] == 1 / 3


class TestRewrite:
    LOG = {"a?": Rewrite(query="fast food Eat", city="Sofia"), "failed?": None}

    def test_attaches_each_rewrite_to_its_answer(self):
        answers = [{"question": "a?", "city_used": None}]
        assert attach_rewrites(answers, self.LOG) == [
            {"question": "a?", "city_used": None, "rewrite": {"city": "Sofia", "query": "fast food Eat"}}]

    def test_failed_and_skipped_rewrites_are_none(self):
        # Skipped: the pipeline asked for the city, so the question isn't in the log.
        attached = attach_rewrites([{"question": "failed?"}, {"question": "skipped?"}], self.LOG)
        assert [a["rewrite"] for a in attached] == [None, None]

    def test_retrieval_records_keep_the_rewrite(self):
        question = {"question": "a?", "city": "Sofia", "section": "Eat"}
        retrieved = [[(0.5, {"id": "Sofia-1", "city": "Sofia", "sections": ["Eat"]})]]
        rewrite = {"city": "Sofia", "query": "fast food Eat"}
        with_rewrite = retrieval_records([question], [{"city_used": None, "rewrite": rewrite}], retrieved)
        failed = retrieval_records([question], [{"city_used": None, "rewrite": None}], retrieved)
        without = retrieval_records([question], [{"city_used": None}], retrieved)
        assert with_rewrite[0]["rewrite"] == rewrite
        assert failed[0]["rewrite"] is None
        assert "rewrite" not in without[0]

    def test_config_logs_time_and_failures(self):
        rewriter = QueryRewriter(caller=None)
        rewriter.log, rewriter.seconds = self.LOG, [1.0, 2.0]
        assert rewrite_config(rewriter) == {"rewrite": True, "rewrite_mean_s": 1.5, "rewrite_failures": 1}

    def test_config_without_any_call(self):
        assert rewrite_config(QueryRewriter(caller=None)) == {
            "rewrite": True, "rewrite_mean_s": None, "rewrite_failures": 0}

    @pytest.mark.parametrize("systems", [["hybrid"], ["hybrid_city_oracle"], ["hybrid_city_detect", "hybrid"]])
    def test_only_city_detect_systems_can_rewrite(self, systems, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["evaluate", "--rewrite", "--retrieval-only", "--systems", *systems])
        with pytest.raises(SystemExit):
            main()
        assert "_city_detect" in capsys.readouterr().err
