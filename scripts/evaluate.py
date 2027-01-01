"""Stage 6: end-to-end evaluation -> retrieval hit rate + answer correctness.

Run (needs Ollama):
    python -m scripts.evaluate                       # all systems on the merged eval set
    python -m scripts.evaluate --limit 5             # quick run: first 5 questions of each file
    python -m scripts.evaluate --judge-only out/answers_*.json   # re-judge saved answers
    python -m scripts.evaluate --judge-model qwen2.5:14b        # try another judge
    python -m scripts.evaluate --retrieval-only                 # hit@3 / hit@10 only, no LLM calls
    python -m scripts.evaluate --eval-set exact --retrieval-only  # another question set (see EVAL_SETS)
    python -m scripts.evaluate --systems hybrid hybrid_city_detect  # only some systems (see SYSTEM_NAMES)
    python -m scripts.evaluate --retrieval-only --k-rrf 60 --tag krrf60  # a tuning experiment
    python -m scripts.evaluate --retrieval-only --systems hybrid_city_detect --rewrite  # query rewriting (needs Ollama)
    python -m scripts.evaluate --retrieval-only --systems llamaindex_city_detect  # the LlamaIndex version
    python -m scripts.evaluate --retrieval-only --systems hybrid hybrid_rerank --rerank-model Xenova/ms-marco-MiniLM-L-6-v2

Design notes:
- Retrieve once per question and reuse the result: hit rate is measured on the
  exact chunks the LLM sees (same K).
- Generation and judging are separate steps: answers are saved first, so you can
  re-judge them (--judge-only) after tweaking JUDGE_RULES without regenerating.
- The question files are merged into one eval set ("eval", 48 questions): one
  number per system, less noise than two small sets.
- Verdict files carry the judge's name (judged_<system>_eval__<judge>.json), so
  runs with different judges don't overwrite each other.
- Every run appends one line to out/results.jsonl (numbers + config): these are
  the two numbers every Stage 7 change should move.
- Unanswerable questions are reported separately: refusing well and answering
  well are different skills.
- --retrieval-only skips generation and judging: it retrieves the top max(HIT_AT)
  chunks, saves them per question (out/retrieved_<system>_<set>.json) and logs hit@3
  and hit@10, overall and per question category, with "mode": "retrieval_only".
  hit@10 shows whether the right chunk is close behind the top 3 (fusion and
  reranking can only promote chunks that are already in the candidates).
- Systems are <retriever>[_city_oracle|_city_detect], retriever in dense, bm25, hybrid,
  hybrid_rerank (hybrid's top --rerank-candidates rescored by a cross-encoder), all on
  the same chunks. The cross-encoder is only loaded when a hybrid_rerank system runs.
  --rerank-fuse fuses the hybrid and reranker orders with RRF (--rerank-k-rrf,
  --rerank-weight) instead of letting the reranker replace the hybrid order. Each record logs "retriever", "chunking" and the settings
  that tuning changes (BM25 k1/b/epsilon, hybrid n_candidates/k_rrf), so runs can be
  told apart. Runs before Stage 7 hybrid search were named rag_sections_max_len*
  (= dense) or rag_hybrid* (= dense, before the chunking rename).
- llamaindex_city_detect (Stage 8b) searches with LlamaIndex's parts. It only runs when asked
  for with --systems, and needs its own index (python -m scripts.build_llamaindex). The
  --k-rrf, --bm25-* and --drop-question-words options don't apply to it. Records log
  "fusion" and the LlamaIndex versions.
- A full run (LLM + judge) takes ~20 min per system: pick a few with --systems.
- Tuning options (--k-rrf, --bm25-weight, --bm25-epsilon, --[no-]drop-question-words) are
  logged with each record. Their defaults are the Stage 7 choice (k_rrf 10, question
  words dropped, bge-reranker-base); before 2026-12-20 the tuned values had to be
  passed as flags, and runs that didn't (the 12-19/12-20 rules7 runs) used k_rrf 60,
  no stopwords and MiniLM. --tag adds a suffix to the system names (hybrid_krrf10),
  so an experiment's per-question files don't overwrite the baseline's.
- _city_detect systems also ask for the city (ASK_CITY) when the question needs one
  ("here", "in town") and none was detected. Questions flagged "needs_city" then expect
  ASK_CITY in every run that didn't know the city (plain and _city_detect), and the
  guide answer in _city_oracle runs; both are graded by rule.
- --rewrite (only _city_detect systems) searches with llama3.2's rewrite of the question
  as well, and adds "_rewrite" to the system name (hybrid_city_detect_rewrite). Each saved
  question gets its "rewrite" ({"city", "query"}, or null if it failed or was skipped).
  Records log the mean time per rewrite and the failures. It calls Ollama even with
  --retrieval-only. scripts.compare_retrieval lists the questions it fixed or broke.
- --limit N adds "_limitN" to the output file names (answers_<system>_<set>_limit5.json),
  so a quick run never overwrites the full set's files.
"""
import argparse
import inspect
import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from src.BM25Retriever import QUESTION_WORDS, BM25Retriever
from src.DenseRetriever import DenseRetriever
from src.HybridRetriever import HybridRetriever
from src.RerankingRetriever import CrossEncoderReranker, RerankingRetriever
from src.LLMCaller import LLMCaller
from src.QueryRewriter import QueryRewriter, Rewrite
from src.pipeline import RAGPipeline
from src.config import ASK_CITY, DEFAULT_LLM, DEFAULT_EMBEDDING, DEFAULT_RERANKER, DEFAULT_RULES, JUDGE_LLM, RULE_VERSIONS
from src.evaluation import cites_chunk_id, hit_rate, is_hit, judge_agreement, judge_answers, summarize_verdicts
from src.fusion import rrf_fuse

# name -> question files merged into one set (pick one with --eval-set)
EVAL_SETS = {
    "hard": ["data/hard_questions.json"],
    "exact": ["data/exact_name_questions.json"],   # rare names/codes: where keyword search should help
    "eval": ["data/sample_questions.json", "data/sample_questions_claude.json"],
    "vague_dev": ["data/vague_dev.json"],     # loose wording, two cities, city only implied: for query rewriting
    "vague_test": ["data/vague_test.json"],   # same mix, held back for the final check: don't tune on it
}
EVAL_SET = "hard"                    # name of the set in file names and results (set by --eval-set)
DATA_FILES = EVAL_SETS[EVAL_SET]
OUT = Path("out")
INDEXES = Path("indexes")
RESULTS_LOG = OUT / "hard_results.jsonl"  # one line per run -> your tracked numbers
HAND_LABELS = Path("data/hand_labels.json")  # hand-graded verdicts -> judge agreement
K = 3                                # the same k the LLM actually sees
HIT_AT = (3, 10)                     # retrieval-only reports hit rate at each of these k
# "sections_max_len" chunking: one chunk per guide section, long sections split
# to at most CHUNK_SIZE words (see scripts/chunk_guides.py).
CHUNKING = "sections_max_len"
RETRIEVERS = ("dense", "bm25", "hybrid", "hybrid_rerank")
CITY_MODES = ("", "_city_oracle", "_city_detect")   # no filter, labelled city, detected city
SYSTEM_NAMES = [f"{retriever}{mode}" for retriever in RETRIEVERS for mode in CITY_MODES]
LLAMAINDEX_SYSTEMS = ["llamaindex_city_detect"]   # Stage 8b: only run when asked for with --systems


# --------------------------------------------------------------------------- systems
# Every system has the same shape: question dict -> (model_answer, retrieved or None, city_used)

def answer_plain(caller: LLMCaller, question: dict) -> tuple[str, None, None]:
    # Stage 1 baseline, no retrieval (see scripts/plain_llm_test.py)
    return caller.ask_llm(question['question'], system="keep the answer under 50 words"), None, None


def answer_rag(rag_pipeline: RAGPipeline, question: dict, city_oracle: bool = False) -> tuple[str, list, str | None]:
    # city_oracle: filter on the labelled city. City detection is a pipeline setting.
    city = question['city'] if city_oracle else None
    rag_response = rag_pipeline.answer(question=question['question'], city=city)
    return rag_response.answer, rag_response.retrieved, rag_response.city


def retrieve_rag(rag_pipeline: RAGPipeline, question: dict, city_oracle: bool = False) -> tuple[None, list, str | None]:
    # Same as answer_rag without the LLM call: model_answer is None.
    city = question['city'] if city_oracle else None
    city_used, retrieved = rag_pipeline.retrieve_chunks(question=question['question'], city=city)
    return None, retrieved, city_used

# --------------------------------------------------------------------------- helpers

def load_eval_set(files: list[str], limit: int | None = None) -> list[dict]:
    """Merge the question files, in order. `limit` keeps the first N of *each* file."""
    questions = []
    for data_file in files:
        questions += json.loads(Path(data_file).read_text(encoding="utf-8"))[:limit]
    return questions


def run_stem(name: str, limit: int | None = None) -> str:
    """<system>_<set>, plus _limit<N> when only part of the set was used."""
    stem = f"{name}_{EVAL_SET}"
    return stem if limit is None else f"{stem}_limit{limit}"


def judged_path(run: str, judge_model: str, out: Path = OUT) -> Path:
    """out/judged_<run>__<judge>.json, with the model tag made filename-safe (qwen2.5:14b -> qwen2.5-14b)."""
    judge_tag = judge_model.replace(":", "-").replace("/", "-")
    return out / f"judged_{run}__{judge_tag}.json"


# --------------------------------------------------------------------------- pipeline steps

def reference_answer(question: dict, city_used: str | None) -> str:
    """What a right answer looks like for this run: asking for the city if the question
    needs one and the run didn't know it, else the guide answer."""
    if question.get("needs_city") and city_used is None:
        return ASK_CITY
    return question["expected_answer"]


def generate(system_fn, questions: list[dict], label: str = "answering") -> tuple[list[dict], list | None]:
    """Run a system over the questions.

    Returns (answers, retrieved): answers keep city/section so results can be
    sliced later; retrieved is None if the system doesn't retrieve.
    """
    answers = []
    retrieved = []
    n = len(questions)
    for i, question in enumerate(questions, start=1):
        print(f"  {label} {i}/{n}", end="\r", flush=True)
        model_answer, retrieved_per_question, city_used = system_fn(question)
        answers.append({**question, "expected_answer": reference_answer(question, city_used),
                        "model_answer": model_answer, "city_used": city_used,
                        "retrieved_ids": None if retrieved_per_question is None
                        else [chunk["id"] for _, chunk in retrieved_per_question]})
        retrieved.append(retrieved_per_question)
    print()
    if all(r is None for r in retrieved):
        retrieved = None
    return answers, retrieved


def attach_rewrites(answers: list[dict], log: dict[str, Rewrite | None]) -> list[dict]:
    """Each answer plus its "rewrite"; None if it failed, or was skipped to ask for the city."""
    attached = []
    for answer in answers:
        rewrite = log.get(answer["question"])
        attached.append({**answer, "rewrite": None if rewrite is None
                         else {"city": rewrite.city, "query": rewrite.query}})
    return attached


def rewrite_config(rewriter: QueryRewriter) -> dict:
    """What to log about a run's rewrites, once it has finished."""
    seconds = rewriter.seconds
    return {"rewrite": True,
            "rewrite_mean_s": round(sum(seconds) / len(seconds), 2) if seconds else None,
            "rewrite_failures": sum(rewrite is None for rewrite in rewriter.log.values())}


def retriever_config(kind: str, retriever) -> dict:
    """What to log about a retriever: its kind and the settings tuning runs change."""
    if kind == "hybrid_rerank":
        # the hybrid's settings, plus the reranker and how many candidates it scores
        return {**retriever_config("hybrid", retriever.base), "retriever": kind,
                "reranker": retriever.reranker.model_name, "rerank_candidates": retriever.n_candidates,
                "rerank_fuse": retriever.fuse, "rerank_k_rrf": retriever.k_rrf,
                "rerank_weight": retriever.rerank_weight}
    if kind == "llamaindex":
        fusion = f"rrf_k{retriever.k_rrf}" if isinstance(retriever, HybridRetriever) else "builtin"
        return {"retriever": kind, "chunking": CHUNKING, "embedding": DEFAULT_EMBEDDING, "fusion": fusion,
                "versions": {package: version(package)
                             for package in ("llama-index-core", "llama-index-retrievers-bm25")}}
    config = {"retriever": kind, "chunking": CHUNKING,
              "embedding": DEFAULT_EMBEDDING if kind in ("dense", "hybrid") else None}
    bm25 = {"bm25": retriever, "hybrid": getattr(retriever, "bm25", None)}.get(kind)
    if bm25 is not None:
        okapi = bm25.bm25
        config["bm25"] = {"k1": okapi.k1, "b": okapi.b, "epsilon": okapi.epsilon,
                          "query_stopwords": sorted(getattr(bm25, "query_stopwords", ()))}
    if kind == "hybrid":
        config["n_candidates"] = retriever.n_candidates
        config["k_rrf"] = getattr(retriever, "k_rrf", inspect.signature(rrf_fuse).parameters["k_rrf"].default)
        config["bm25_weight"] = getattr(retriever, "bm25_weight", 1.0)
    return config


def retrieval_records(questions: list[dict], answers: list[dict], retrieved: list) -> list[dict]:
    """Per-question retrieval results to save: chunk ids, scores and whether it's a hit at each k."""
    return [
        {
            **{key: q[key] for key in ("question", "city", "section", "category") if key in q},
            "city_used": a["city_used"],
            **({"rewrite": a["rewrite"]} if "rewrite" in a else {}),
            "hit": {str(k): is_hit(q, r[:k]) for k in HIT_AT},  # None for unanswerable questions
            "retrieved": [{"id": chunk["id"], "score": round(score, 4)} for score, chunk in r],
        }
        for q, a, r in zip(questions, answers, retrieved)
    ]


def hit_rates_at(questions: list[dict], retrieved: list) -> dict:
    """{"3": hit@3, "10": hit@10}; retrieved must hold at least max(HIT_AT) chunks per question."""
    return {str(k): hit_rate(questions, [r[:k] for r in retrieved]) for k in HIT_AT}


def hit_rates_by_category(questions: list[dict], retrieved: list) -> dict:
    """Same as hit_rates_at, per question["category"] (only answerable questions count)."""
    by_category = {}
    for category in sorted({q["category"] for q in questions if "category" in q}):
        pairs = [(q, r) for q, r in zip(questions, retrieved)
                 if q.get("category") == category and q["section"] is not None]
        if pairs:
            qs, rs = zip(*pairs)
            by_category[category] = {"n": len(qs), **hit_rates_at(list(qs), list(rs))}
    return by_category


def evaluate_retrieval(name: str, questions: list[dict], answers: list[dict], retrieved: list,
                       limit: int | None = None, config: dict | None = None) -> dict:
    save_json(retrieval_records(questions, answers, retrieved), OUT / f"retrieved_{run_stem(name, limit)}.json")
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": name,
        "mode": "retrieval_only",
        "dataset": EVAL_SET,
        "data_files": DATA_FILES,
        "limit": limit,
        "n_questions": len(questions),
        "k": max(HIT_AT),
        **(config or {}),
        "hit_rate": hit_rate(questions, [r[:K] for r in retrieved]),  # hit@K, comparable with full runs
        "hit_at": hit_rates_at(questions, retrieved),
        "by_category": hit_rates_by_category(questions, retrieved),
    }


def summarize_split(judged: list[dict]) -> dict:
    """Overall summary, plus answerable/unanswerable ones when items carry a section."""
    summary = summarize_verdicts(judged)
    # Share of answers that cite chunk ids, which mean nothing to a traveller (prompt v6 targets it).
    summary["cites_chunk_ids"] = (sum(cites_chunk_id(j.get("model_answer")) for j in judged) / len(judged)
                                  if judged else None)
    if judged and all("section" in item for item in judged):
        summary["answerable"] = summarize_verdicts([j for j in judged if j["section"] is not None])
        summary["unanswerable"] = summarize_verdicts([j for j in judged if j["section"] is None])
    return summary


def load_hand_labels() -> list[dict]:
    return json.loads(HAND_LABELS.read_text(encoding="utf-8")) if HAND_LABELS.exists() else []


def evaluate_run(name: str, judge: LLMCaller,
                 questions: list[dict], answers: list[dict], retrieved: list | None,
                 limit: int | None = None, config: dict | None = None) -> dict:
    hr = hit_rate(questions, retrieved) if retrieved is not None else None

    print("  judging...")
    judged = judge_answers(judge, answers)
    save_json(judged, judged_path(run_stem(name, limit), judge.model_name))

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": name,
        "dataset": EVAL_SET,
        "data_files": DATA_FILES,
        "limit": limit,
        "n_questions": len(questions),
        "k": K if retrieved is not None else None,
        "llm": DEFAULT_LLM,
        "judge": judge.model_name,
        **(config or {}),
        "hit_rate": hr,
        "judge_agreement": judge_agreement(judged, load_hand_labels()),
        **summarize_split(judged),
    }


def judge_only(path: Path, judge: LLMCaller) -> dict:
    """Re-judge an existing answers file (e.g. out/out.json) without regenerating."""
    answers = json.loads(path.read_text(encoding="utf-8"))
    print(f"judging {path} ({len(answers)} answers)...")
    judged = judge_answers(judge, answers)
    run = path.stem.removeprefix("answers_")
    save_json(judged, judged_path(run, judge.model_name))
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": f"judge_only:{path.name}",
        "dataset": run,
        "data_files": [str(path)],
        "n_questions": len(answers),
        "llm": DEFAULT_LLM,
        "judge": judge.model_name,
        "hit_rate": None,  # retrieval isn't re-run
        "judge_agreement": judge_agreement(judged, load_hand_labels()),
        **summarize_split(judged),
    }


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def fmt(x: float | None) -> str:
    return "  -  " if x is None else f"{x:.3f}"


def log_result(record: dict) -> None:
    with RESULTS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    line = f"{record['name']:<12} {record['dataset']:<28} hit_rate={fmt(record['hit_rate'])}"
    if record.get("mode") == "retrieval_only":
        hits = "  ".join(f"hit@{k}={fmt(v)}" for k, v in record["hit_at"].items())
        print(f"{record['name']:<36} {record['dataset']:<8} {hits}  (retrieval only)")
        for category, c in record["by_category"].items():
            hits = "  ".join(f"hit@{k}={fmt(c[k])}" for k in record["hit_at"])
            print(f"    {category:<14} n={c['n']:<3} {hits}")
        return
    line += (f"  accuracy={fmt(record['accuracy'])}  "
             f"score={fmt(record['score'])}  errors={record['error']}/{record['n']}")
    agreement = record.get("judge_agreement") or {}
    if agreement.get("n"):
        line += f"  judge_agreement={agreement['agree']}/{agreement['n']}"
    if record.get("cites_chunk_ids") is not None:
        line += f"  cites_ids={fmt(record['cites_chunk_ids'])}"
    if "unanswerable" in record:
        line += (f"  | answerable acc={fmt(record['answerable']['accuracy'])}"
                 f"  unanswerable acc={fmt(record['unanswerable']['accuracy'])}")
    print(line)


# --------------------------------------------------------------------------- main

def main() -> None:
    # --eval-set overrides these module constants: they go into file names and log records.
    global EVAL_SET, DATA_FILES
    parser = argparse.ArgumentParser(description="Stage 6 evaluation: hit rate + LLM-as-judge.")
    parser.add_argument("--eval-set", choices=EVAL_SETS, default=EVAL_SET,
                        help=f"question set to use (default {EVAL_SET})")
    parser.add_argument("--limit", type=int, help="only use the first N questions of each file")
    parser.add_argument("--systems", nargs="+", choices=SYSTEM_NAMES + LLAMAINDEX_SYSTEMS, default=SYSTEM_NAMES,
                        metavar="SYSTEM",
                        help=f"systems to run (default: all): {', '.join(SYSTEM_NAMES)}; "
                             f"only when asked for: {', '.join(LLAMAINDEX_SYSTEMS)}")
    parser.add_argument("--retrieval-only", action="store_true", help="only evaluate the retrieval of chunks")
    tuning = parser.add_argument_group("tuning (logged with each record)")
    tuning.add_argument("--k-rrf", type=int, default=10, help="hybrid: RRF constant (default 10)")
    tuning.add_argument("--bm25-weight", type=float, default=1.0, help="hybrid: BM25's RRF weight, dense is 1.0")
    tuning.add_argument("--bm25-epsilon", type=float, default=0.25, help="BM25 IDF floor (default 0.25)")
    tuning.add_argument("--drop-question-words", action=argparse.BooleanOptionalAction, default=True,
                        help="BM25: drop QUESTION_WORDS from queries (default on; --no-drop-question-words keeps them)")
    tuning.add_argument("--rerank-model", default=DEFAULT_RERANKER,
                        help=f"hybrid_rerank: cross-encoder (default {DEFAULT_RERANKER})")
    tuning.add_argument("--rerank-candidates", type=int, default=20,
                        help="hybrid_rerank: hybrid results the cross-encoder rescores (default 20)")
    tuning.add_argument("--rerank-fuse", action="store_true",
                        help="hybrid_rerank: RRF of hybrid and reranker orders instead of replacing")
    tuning.add_argument("--rerank-k-rrf", type=int, default=60, help="hybrid_rerank --rerank-fuse: RRF constant")
    tuning.add_argument("--rerank-weight", type=float, default=1.0,
                        help="hybrid_rerank --rerank-fuse: reranker's RRF weight, hybrid is 1.0")
    tuning.add_argument("--rules", choices=sorted(RULE_VERSIONS), default=DEFAULT_RULES,
                        help=f"answer prompt version (default {DEFAULT_RULES}); v6 and v7 also send excerpts without chunk ids")
    tuning.add_argument("--rewrite", action="store_true",
                        help="_city_detect systems: also search with an LLM rewrite of the question")
    tuning.add_argument("--tag", help="suffix for system names and files, e.g. krrf10")
    parser.add_argument("--judge-only", type=Path, nargs="+", metavar="ANSWERS_JSON",
                        help="re-judge saved answers files instead of generating")
    parser.add_argument("--judge-model", default=JUDGE_LLM, help=f"Ollama model for the judge (default {JUDGE_LLM})")
    args = parser.parse_args()
    if args.rewrite and not all(name.endswith("_city_detect") for name in args.systems):
        parser.error("--rewrite only works with _city_detect systems: choose them with --systems")

    EVAL_SET, DATA_FILES = args.eval_set, EVAL_SETS[args.eval_set]

    OUT.mkdir(exist_ok=True)
    caller = LLMCaller()                 # generates the answers
    judge = LLMCaller(args.judge_model)  # grades them

    if args.judge_only:
        for path in args.judge_only:
            log_result(judge_only(path, judge))
        return

    # All retrievers search the same chunks.
    dense = DenseRetriever.load(indexes_path=str(INDEXES / CHUNKING))
    bm25 = BM25Retriever.load(indexes_path=str(INDEXES / CHUNKING), epsilon=args.bm25_epsilon,
                              query_stopwords=QUESTION_WORDS if args.drop_question_words else frozenset())
    hybrid = HybridRetriever(dense, bm25, k_rrf=args.k_rrf, bm25_weight=args.bm25_weight)
    retrievers = {"dense": dense, "bm25": bm25, "hybrid": hybrid}
    if any(name.startswith("hybrid_rerank") for name in args.systems):   # load the cross-encoder only if needed
        retrievers["hybrid_rerank"] = RerankingRetriever(hybrid, CrossEncoderReranker(args.rerank_model),
                                                         n_candidates=args.rerank_candidates,
                                                         fuse=args.rerank_fuse, k_rrf=args.rerank_k_rrf,
                                                         rerank_weight=args.rerank_weight)
    if any(name in LLAMAINDEX_SYSTEMS for name in args.systems):   # import LlamaIndex only if needed
        from src.llamaindex_version.system import load_llamaindex_retriever
        retrievers["llamaindex"] = load_llamaindex_retriever(indexes_path=str(INDEXES / CHUNKING))

    k = max(HIT_AT) if args.retrieval_only else K   # retrieval-only fetches more to measure hit@10
    # name -> (pipeline, city_oracle, retriever kind)
    systems = {}
    for kind, retriever in retrievers.items():
        if kind == "llamaindex":
            from src.llamaindex_version.llm import LlamaIndexCaller, LlamaIndexRewriter
            kind_caller = LlamaIndexCaller()
            rewriter = LlamaIndexRewriter() if args.rewrite else None
        else:
            kind_caller = caller
            rewriter = QueryRewriter(caller) if args.rewrite else None

        rules = RULE_VERSIONS[args.rules]
        plain = RAGPipeline(retriever=retriever, caller=kind_caller, k=k, **rules)
        detect = RAGPipeline(retriever=retriever, caller=kind_caller, k=k, detect_city_flag=True, ask_city_flag=True,
                             rewriter=rewriter, **rules)
        systems[kind] = (plain, False, kind)
        systems[f"{kind}_city_oracle"] = (plain, True, kind)
        systems[f"{kind}_city_detect"] = (detect, False, kind)
    systems = {name: systems[name] for name in args.systems}
    system_step = retrieve_rag if args.retrieval_only else answer_rag

    questions = load_eval_set(DATA_FILES, args.limit)
    for name, (rag_pipeline, city_oracle, kind) in systems.items():
        config = {**retriever_config(kind, retrievers[kind]), "rules": args.rules}
        if args.rewrite:
            name = f"{name}_rewrite"
        if args.tag:
            name = f"{name}_{args.tag}"
        system_fn = lambda q, p=rag_pipeline, o=city_oracle: system_step(p, question=q, city_oracle=o)
        print(f"{name} on {EVAL_SET} ({len(questions)} questions)" + (" -- retrieval only" if args.retrieval_only else ""))
        answers, retrieved = generate(system_fn, questions, label="retrieving" if args.retrieval_only else "answering")
        if rag_pipeline.rewriter is not None:
            answers = attach_rewrites(answers, rag_pipeline.rewriter.log)
            config.update(rewrite_config(rag_pipeline.rewriter))
        if args.retrieval_only:
            log_result(evaluate_retrieval(name, questions, answers, retrieved, args.limit, config))
        else:
            save_json(answers, OUT / f"answers_{run_stem(name, args.limit)}.json")
            log_result(evaluate_run(name, judge, questions, answers, retrieved, args.limit, config))


if __name__ == "__main__":
    main()
