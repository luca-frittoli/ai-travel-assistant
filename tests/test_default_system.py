"""Tests for src.default_system: the Stage 7 default system, built in one place."""
import pytest

from src.BM25Retriever import QUESTION_WORDS
from src.config import DEFAULT_LLM, EXCERPT_IDS, QUESTION_RULES
from src.default_system import load_default_pipeline
from src.DenseRetriever import DenseRetriever


@pytest.fixture
def index(tmp_path, fake_embedding, chunks):
    retriever = DenseRetriever(chunks, indexes_path=str(tmp_path))
    retriever.create_embedding_matrix()
    retriever.save()
    return str(tmp_path)


def test_uses_the_stage_7_settings(index):
    pipeline = load_default_pipeline(index)
    assert pipeline.k == 3
    assert pipeline.detect_city_flag and pipeline.ask_city_flag
    assert pipeline.question_rules == QUESTION_RULES
    assert pipeline.excerpt_ids == EXCERPT_IDS
    assert pipeline.rewriter is not None
    assert pipeline.caller.model_name == DEFAULT_LLM
    assert pipeline.retriever.k_rrf == 10
    assert pipeline.retriever.n_candidates == 20
    assert pipeline.retriever.bm25_weight == 1.0
    assert pipeline.retriever.bm25.query_stopwords == QUESTION_WORDS


def test_missing_index_raises_file_not_found(tmp_path, fake_embedding):
    with pytest.raises(FileNotFoundError):
        load_default_pipeline(str(tmp_path / "nothing"))
