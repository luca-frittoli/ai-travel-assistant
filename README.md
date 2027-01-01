# ai-travel-assistant

> 🚧 **Work in progress** — this is a personal learning project, built step by step.

"Ask the Guidebook" is a question-answering assistant over a small set of [Wikivoyage](https://en.wikivoyage.org/) city guides. Ask it things like *"What's the cheapest way to get from Lisbon airport to the centre?"* and it answers using only the guides, replies "Not in the guide." when the answer isn't there, and asks which city you mean when the question depends on it.

## Goals

- **Learn how LLM/RAG systems work from the inside**: ingestion, chunking, embeddings, retrieval and grounded generation are all built by hand, without frameworks like LangChain or LlamaIndex (those come at the very end, for comparison).
- **Measure, don't guess**: a hand-checked evaluation set is used to compare the RAG pipeline against a bare LLM and to judge every later change.
- **Keep it local and free**: the LLM runs through [Ollama](https://ollama.com/) and embeddings are computed locally with [fastembed](https://github.com/qdrant/fastembed).

## Status

| Stage | Description | Status |
|---|---|---|
| 0 | Setup (environment, first LLM call) | ✅ |
| 1 | Baseline and evaluation set | ✅ |
| 2 | Ingestion of Wikivoyage guides | ✅ |
| 3 | Chunking with metadata | ✅ |
| 4 | Embeddings and retrieval (hit rate@5) | ✅ |
| 5 | Grounded generation with citations | ✅ |
| 6 | Automated evaluation (LLM-as-judge) | ✅ |
| 7 | Improvements (hybrid search, reranking, city detection, query rewriting) | ✅ |
| 8a | Simple UI (Streamlit chat page) | ✅ |
| 8b | Rebuild with a RAG framework (LlamaIndex) | ✅ (write-up to come) |

The full roadmap is in [`docs/project_guide.md`](docs/project_guide.md).

## Project structure

```
app.py     chat page (Streamlit)
data/      downloaded guides, chunks and evaluation set
docs/      project guide and notes
scripts/   runnable pipeline steps
src/       core code
```

## Default settings

The setup chosen in Stage 7, with the measurements behind it in [`docs/stage7_guide.md`](docs/stage7_guide.md):

| Step | Default | Alternatives |
|---|---|---|
| Chunks | one per guide section, split at 300 words (`sections_max_len`) | |
| Retrieval | hybrid: `BAAI/bge-small-en-v1.5` embeddings + BM25 without question words, 20 candidates each, merged with RRF (`k_rrf=10`) | `dense`, `bm25`, `hybrid_rerank` (`bge-reranker-base`, about 5 s more per question on CPU) |
| City | detected from the question and used as a filter; if the question needs a city and names none, the assistant asks for it | no filter, or the labelled city (`_city_oracle`, evaluation only) |
| Query rewriting | on: `llama3.2` guesses the city and writes a search query, searched alongside the original question (about 2 s more on CPU) | leave out `--rewrite` |
| Answer | `llama3.2`, prompt `v7`, top 3 chunks, sent without their ids | `--rules v5` or `v6` |

This is `hybrid_city_detect` with `--rewrite`. The evaluation script runs every system unless told otherwise, so ask for it explicitly:

```bash
python -m scripts.evaluate --systems hybrid_city_detect --rewrite                    # answers + judge
python -m scripts.evaluate --systems hybrid_city_detect --rewrite --retrieval-only   # hit rate only, no judge
```

In code, build it with `load_default_pipeline()` from [`src/default_system.py`](src/default_system.py). If you build `HybridRetriever` and `RAGPipeline` by hand, these options are off (or `k_rrf=60`) unless you pass them.

With these settings, the right guide section is in the top 3 chunks for 113 of the 121 answerable evaluation questions.

## Getting started

```bash
git clone https://github.com/luca-frittoli/ai-travel-assistant.git
cd ai-travel-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

You'll also need [Ollama](https://ollama.com/) installed with a model pulled locally. Configuration goes in a `.env` file (not committed).

### Models

Two local models are used, both set in [`src/config.py`](src/config.py):

| Role | Default | Download | Free memory needed |
|---|---|---|---|
| Generator (answers questions) | `llama3.2` (3B) | ~2 GB | ~4 GB, runs almost anywhere |
| Judge (grades answers in the evaluation) | `mistral-small` (24B) | ~14 GB | ~16 GB |

```bash
ollama pull llama3.2
ollama pull mistral-small   # only needed for the evaluation
```

Minimum specs for the `mistral-small` judge: a Mac with **24 GB** unified memory (32 GB+ is comfortable), an NVIDIA GPU with **16 GB** VRAM, or CPU-only with 32 GB RAM (works, but a full evaluation takes hours).

On a smaller machine, pick a lighter judge with `--judge-model`:

| Judge | Download | Fits on |
|---|---|---|
| `qwen2.5:14b` | ~9 GB | 16 GB Mac / 12 GB GPU |
| `gemma3:12b` | ~8 GB | 16 GB Mac / 10 GB GPU |
| `qwen2.5:7b` | ~5 GB | 8–16 GB machines (noticeably weaker) |

```bash
python -m scripts.evaluate --judge-model qwen2.5:14b
```

Smaller judges make more mistakes, so check the `judge_agreement` number the evaluation prints: it compares the judge's verdicts with hand-graded ones in `data/hand_labels.json`. Don't use the generator model as its own judge: it grades its own answers too generously.

### Try it

Build the index once. This downloads the guides, splits them into chunks and embeds them:

```bash
python -m scripts.get_guides
python -m scripts.chunk_guides
python -m scripts.chunk_guides_fixed
python -m scripts.embedding
```

Then, with Ollama running, start the chat page:

```bash
streamlit run app.py
```

It opens in your browser and is only reachable from your computer. Name a city in your question, or pick one in the menu. If the question needs a city and there is none, the page asks which one. Under each answer you can see the guide sections it searched, with links.

### The LlamaIndex version

Stage 8b rebuilds the same system with LlamaIndex parts, in `src/llamaindex_version/`. It's optional, and needs its own index:

```bash
python -m scripts.build_llamaindex
ASSISTANT_VERSION=llamaindex streamlit run app.py
```

Compared with the default system:

| | Default | LlamaIndex |
|---|---|---|
| Right section in the top 3 (121 questions) | 113 | 113 |
| Answers graded correct, blind (12 questions) | 8 | 8 |
| Start-up, including the first search | 0.97 s | 4.57 s |
| Search per question, without query rewriting | 6.4 ms | 9.2 ms |
| Non-blank lines of code | 243 | 190 |

Twelve questions are too few to show a small difference in the answers. `python -m scripts.compare_versions speed` repeats the timings.

## License

MIT. Guide content comes from Wikivoyage and is licensed under [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/).
