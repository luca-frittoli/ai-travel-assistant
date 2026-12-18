# Stage 7 guide: improvements

Notes on where Stage 7 stands (updated 2026-12-13), what to do next, and how each
improvement works. The first version of this guide was written on 2026-11-29; its
explanations of hybrid search and reranking are kept below as reference.

## Done since 2026-11-29

- **Retrieval-only mode**: `--retrieval-only` logs hit@3 and hit@10, overall and per
  category, with no LLM calls. `--eval-set` picks the question set (`eval`, `hard`,
  `exact`, the last one built around exact names like "A3247").
- **Naming fixed**: the chunking is now called `sections_max_len`, and runs are named
  after the retriever (`dense`, `bm25`, `hybrid`, `hybrid_rerank`), plus
  `_city_oracle` / `_city_detect`.
- **Hybrid search**: tokenizer (casefold, strip accents), `BM25Retriever`, `rrf_fuse`
  and `HybridRetriever`, with tuning flags (`--k-rrf`, `--bm25-weight`, BM25 epsilon,
  dropping question words). Kept: question words dropped, `k_rrf=10`.
- **Reranking**: `RerankingRetriever` rescores hybrid's top 20 with a cross-encoder
  (`--rerank-model`), optionally fused with the hybrid order (`--rerank-fuse`).
- **Answer prompt**: `QUESTION_RULES` is v5 of the 2026-12-08 prompt sweep. It answers
  partial matches, says "no" only when an excerpt says so, and otherwise replies
  exactly "Not in the guide.".
- **Asking for the city**: when a question needs a city and none is given or
  detected, `RAGPipeline` replies `ASK_CITY` ("Which city are you asking about?")
  instead of guessing. This is the answer for the `no_city` hard questions.
- **Grading fixes**:
  - Refusals are graded by rule, without the judge: incorrect on answerable
    questions, correct on unanswerable ones. This covers the exact "Not in the guide."
    and, since 2026-12-13, reworded ones ("The answer is missing.", "The guide
    excerpts do not mention X") with any chunk citations stripped.
  - Asking for the city is graded by rule too.
  - Before 2026-12-08, mistral-small graded refusals on answerable questions as
    correct, so judged results from v1 runs logged before then are inflated.
    For example, `hybrid_noqw_krrf10` on hard logged 0.67 accuracy, but 7/24 when
    recounted.
- **Data**: "Can I go surfing in Bilbao?" is now answerable (Mundaka, in Go next).

## Where things stand

### Retrieval (hit@3)

| Retriever | hard (22) | exact (8) | eval (40) |
|---|---|---|---|
| dense | 0.77 | 0.50 | |
| bm25 | 0.59 | **1.00** | |
| hybrid (no question words, k_rrf=10) | **0.82** | 0.88 | 0.97 |
| hybrid + rerank, MiniLM | 0.82 | 0.88 | 1.00 |
| hybrid + rerank, bge-reranker-base | **0.82** | **1.00** | **1.00** |
| hybrid + rerank, bge, fused | 0.77 | 1.00 | 1.00 |

(Counts are answerable questions. Dense on `eval` was 1.00 before Stage 7.)

- Dense and BM25 fail on different questions: BM25 wins the exact-name set, dense
  wins the hard set. Hybrid is the only one that is good on both.
- Reranking with bge-reranker-base fixes the exact set and doesn't hurt elsewhere.
  Fusing it with the hybrid order costs a question on hard and gains nothing.
- hit@10 on hard is 1.00 with the bge reranker: the right chunk is always in the
  candidates. The remaining misses are ordering, not recall.

### Answers (judge `mistral-small`, k=3, rules v5, city detection)

| System | hard (24) acc / score | eval (48) acc / score |
|---|---|---|
| hybrid | 0.71 / 0.75 | 0.79 / 0.81 |
| hybrid + rerank (bge) | **0.83 / 0.83** | 0.73 / 0.77 |

- The reranker gains 3 questions on hard and loses 3 on eval. With these set sizes
  (one question is 4 points on hard, 2 on eval), that's noise: **no winner yet**.
- On eval, unanswerable questions are 7/8 correct in both runs. The misses are on
  answerable questions.
- Before choosing, two things have to be fixed: the judge (next section) and the
  sample size.

### The judge is the weak link

The judge agreed with the hand labels (`data/hand_labels.json`) on only **15 of 26**
v2/v5 answers, mostly correct vs partial. With differences between systems this
small, a judge this noisy can flip the conclusion. Refusals are now graded by rule;
everything else still depends on the judge.

## Recommended order

1. **Re-judge the saved answers** (`--judge-only out/answers_*.json`, started
   2026-12-13) with the new refusal rule, and check `judge_agreement`. Compare with
   the numbers above, which were judged before reworded refusals were graded by rule.
2. **Make the judge agree with you.** Tighten `JUDGE_RULES` with a clear definition of
   "partial" (for example: has the key fact but misses a part the question asks for,
   versus has the key fact plus extra detail, which is correct). Iterate with
   `--judge-only` on the saved answers (seconds, no generation) until agreement with
   the hand labels is above ~80%. Hand-label more answers if 26 isn't enough to tell.
3. **More questions, then pick the default system.** Hybrid vs hybrid + rerank is
   within noise. Add questions, especially answerable hard ones and exact-name ones,
   then rerun both with one judge.
4. **Generation.** If answers on retrieved chunks are still wrong after 1-3, work on
   the prompt or the model (a 3B model is the likely ceiling), not on retrieval.
   - **Citations for users, not for evaluation.** Some answers cite excerpts by chunk
     id ("Milan-032: Milan>Do"). That's useful for evaluation but means nothing to a
     traveller. Cite the section name instead ("see *Get in*") or just "the guide".
     Evaluation doesn't need ids in the text: the pipeline already knows which chunks
     it retrieved, so log those next to each answer. Without ids in answers,
     `is_refusal` would no longer need to strip them.

     Two things cause the ids, so the fix is code plus prompt, not prompt alone:
     - `src/pipeline.py:31` labels each excerpt `{chunk['id']}: {chunk['text']}`, and
       the model copies the label. A 3B model follows "don't cite chunk ids"
       unreliably while the ids are in front of it, so **stop sending them**. The
       chunk text already starts with its section path (`Milan>Eat>...`), which is
       what it should cite.
     - The v5 rule "answer no **and quote it**" produces most of the remaining
       citations (14 of 144 rules5 answers; the instruction even leaks: "No, and
       quote Dublin-013-2: ..."). Replace it with something like "answer no and give
       the reason, mentioning the guide section if useful (for example 'according to
       the guide's *Eat* section')".

     Risk: "quote it" may be part of why v5 beat v2 on "no" questions, because
     quoting forces the model to ground the "no" in an excerpt. Treat this as prompt
     v6: rerun one system on `eval` and `hard`, then compare the score and the share of
     answers that cite ids.
5. **Remaining retrieval ideas**, only if hit@3 becomes the bottleneck again:
   query rewriting, a soft city filter, `multi_city` handling (see below).

## Hybrid search (done)

### The problem it solves

Dense embeddings capture *meaning*: "cheap ways to get around" matches a chunk about
"trolleybuses for 6 lei" with no words in common. But they blur *exact tokens*:
"S8", "A3247", "Linate", "pastéis de nata", "30 kr" are rare strings that a small
model like bge-small barely tells apart. Keyword search does the opposite: exact on
rare tokens, no sense of meaning. Hybrid search runs both and merges the results.

### BM25

The standard keyword score. For each query term in a chunk, it adds:

- **IDF**: rare words count a lot ("Malpensa"), common ones almost nothing
  ("the", "city").
- **TF with saturation**: a word appearing 5 times counts more than once, but not 5
  times more (parameter `k1`, about 1.2–2).
- **Length normalisation**: a long "Eat" section doesn't win just because it has
  more words (parameter `b`, about 0.75).

`rank_bm25.BM25Okapi` computes it. Your part is the **tokenizer**, which matters more
than the parameters:

- lowercase, and split on non-word characters
- strip accents (`unicodedata.normalize("NFKD", ...)`), so "Belem" matches "Belém"
  and "Munchen" matches "München"
- consider dropping stopwords
- index the same `chunk["text"]`, including the `Lisbon>Get in>...` header, so city
  and section words are searchable too

### Merging the two rankings

Their scores are on different scales: cosine is about 0.3–0.9, BM25 is 0 to 20+.

- **Reciprocal Rank Fusion (RRF)**, recommended to start:
  `score(chunk) = Σ 1 / (60 + rank_in_list)` over both lists. It uses ranks only,
  needs no tuning and is hard to get wrong.
- **Weighted sum**: min-max normalise each score list, then
  `α·dense + (1−α)·bm25`. Tunable, but with 24–48 questions you'd be fitting α to
  noise.

### Fitting it into the code

- Write a `BM25Retriever` with the same `search(query, k, city)` signature as
  `DenseRetriever`, including the city filter (score everything, then restrict to
  the city's indices, as now).
- Write a `HybridRetriever(dense, bm25)` whose `search` gets about 20 candidates
  from each, fuses them, and returns the top k as `[(score, chunk)]`.
- `RAGPipeline` and `hit_rate` then work without changes, because the interface is
  the same.
- Start with tests: a query containing "A3247" should rank the Bilbao Get in chunk
  first with BM25.
- Compare three runs on hit rate@3: dense, bm25, hybrid. Plain BM25 sometimes beats
  dense on this kind of data, and that's worth knowing.

### Expectations

On the original 48 questions the hit rate is already 1.00, so gains will show on the
hard set and `data/sample_questions_2.json`. Add a few questions built around exact
names ("what does the A3247 cost?") to test this properly.

## Other improvements

### Reranking (done)

Embeddings encode the query and each chunk *separately* (bi-encoder): fast but rough.
A **cross-encoder** reads query and chunk *together* and outputs one relevance score:
much more accurate, but too slow to run on all 571 chunks. So it's used in two stages:

1. hybrid search returns about 20 candidates
2. the cross-encoder rescores them
3. keep the top 3

fastembed has one built in (`fastembed.rerank.cross_encoder.TextCrossEncoder`, for
example an ms-marco MiniLM model), so it stays local. It only helps when the right
chunk is in the top 20 but not the top 3, so hit@10/@20 from the retrieval-only mode
tells you in advance whether it's worth it.

### Metadata filtering (remaining ideas)

- **Soft filter**: boost the detected city instead of excluding everything else
  (safer when detection is wrong).
- **multi_city questions**: detection currently gives up. Mentions like "heading to
  Sofia" or "Where should I go in Munich" could be resolved by the LLM, or by keeping
  the city closest to the question word.
- **Section filtering**: map "get from the airport" to *Get in*, "dish" to *Eat*.
  Try it as a boost, not a hard filter.

### Query rewriting

Have the LLM rephrase the question before retrieval.

- **Expansion/clarification**: "Is there a fixed taxi fare from Malpensa?" becomes
  "Milan Malpensa airport taxi fixed fare city centre". The LLM knows Malpensa is in
  Milan, which fixes some `no_city` cases the alias list can't.
- **Multi-query**: generate 3 phrasings, retrieve for each, fuse with RRF (same code
  as hybrid search).
- **HyDE**: have the LLM write a fake answer and embed that instead of the question.
  It works because answers look more like chunks than questions do.

The downside is one extra LLM call per question, and llama3.2 3B may add details that
aren't in the question. Log the rewritten query next to each answer to see when it
does.

## How to measure each change

- One change per run. Log hit rate@3 and score, overall and per category, on both
  `eval` and `hard`.
- Treat differences below about 5 points (48 questions) or 8 points (24 questions) as
  noise. Rely on per-category changes and on reading the actual answers.
- After the prompt change, hand-check 15–20 fresh verdicts: new answer wording can
  shift how much the judge agrees with your grades.
