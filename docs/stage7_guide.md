# Stage 7 guide: improvements

Notes on where Stage 7 stands (updated 2026-12-26), what to do next, and how each
improvement works. The first version of this guide was written on 2026-11-29; its
explanations of hybrid search and reranking are kept below as reference.

## Notes from 2026-12-26

- **`is_refusal` fixed** (d68c74a). It now also accepts "the guide (excerpt) does not
  (explicitly) state/mention …" and a "No." lead-in. No full re-judge was needed: the
  only v7 verdict that changes is hybrid eval's Duomo answer (incorrect → correct), so
  hybrid eval goes from 0.719 to **0.740**. The judged files in `out/` are updated;
  `out/results.jsonl` still has the 0.719 logged by the original run.
- **v7 is now the default prompt**, in `RAGPipeline` and `scripts.evaluate`
  (`DEFAULT_RULES` in `src/config.py`). It is about even with v5 by hand grading and
  doesn't show chunk ids to travellers. The default also sends excerpts without ids,
  which v7 needs. `--rules v5` gives the old behaviour.
- **Hybrid is the default system for now** (`hybrid_city_detect`, since later the same day
  with `--rewrite`, see "Query rewriting" below); rerank stays as an option. Retrieval time per question, on all 110 questions with city detection
  (k=3, CPU only, `bge-reranker-base` on 20 candidates):

  | System | mean | median | p95 | max |
  |---|---|---|---|---|
  | hybrid | 0.009 s | 0.009 s | 0.013 s | 0.018 s |
  | rerank | 4.83 s | 4.76 s | 5.70 s | 6.06 s |

  Rerank scores about 0.75 vs 0.70 for hybrid over the 110 answers, 5 points that could
  partly be judge noise: too uncertain a gain for almost 5 s more per question. Look at
  it again with a GPU or a faster reranker that does as well on exact names (MiniLM takes
  about 1 s but scored 0.88 vs 1.00 there).
- This is a decision, not a code setting: `scripts.evaluate` still runs every system
  unless `--systems` is given.
- **Held-out judge check done** (`scripts/judge_check.py`): the new judge rules did not
  beat the old ones (from 31fa8c1). `mistral-small` graded the same 135 hand-labelled
  answers with both:

  | | new rules | old rules |
  |---|---|---|
  | agrees with the hand label | 99 (73%) | 106 (79%) |
  | only this one agrees | 8 | 15 |
  | graded lower than by hand | 32 | 23 |
  | graded higher than by hand | 4 | 6 |
  | mean score (0.66 by hand) | 0.54 | 0.59 |

  - The gap may be chance (sign test on the 23 answers where only one agrees: p = 0.21).
    The set may also favour the old rules, which were written after auditing Stage 6
    answers. These are older answers, some with chunk ids, so v7 answers may differ.
  - The new rules are too strict: they mark 17 of the 76 correct answers partial (old
    rules: 9), often for harmless extra details.
  - **Decision: keep the new rules and stop tuning them.** Going back would mean
    re-judging the saved runs for a difference that may not be real. Read judge scores
    as probably too low, and check close comparisons by hand.
  - The other 77 judge-graded labels were not run (`--all` adds them).

### Query rewriting (done, default for now)

- **How it works.** One llama3.2 call turns the question into a city and a short search
  query (`src/QueryRewriter.py`, `REWRITE_RULES` in `src/config.py`). `RAGPipeline`
  searches with the original question and with the rewrite, and merges the two with
  `rrf_fuse` (k_rrf=10, original first).
  - The LLM's city is a guess: it only filters the rewritten search. A given or detected
    city always wins, and if the question names several cities, a guess that isn't one
    of them is ignored.
  - The answer prompt still gets the original question. Questions that get `ASK_CITY`
    skip the rewriter, and an unusable reply falls back to the original question alone.
- **Retrieval, hit@3** (`hybrid_city_detect`, without → with `--rewrite`):

  | Set | without | first prompt | final prompt |
  |---|---|---|---|
  | hard | 25/30 | 25/30 | 25/30 |
  | exact | 28/30 | 27/30 | 29/30 |
  | eval | 39/41 | 38/41 | 39/41 |
  | vague_dev | 8/10 | 9/10 | 10/10 |
  | vague_test (held back) | 10/10 | not run | 10/10 |
  | **all** | **110/121** | | **113/121** (5 fixed, 2 broken) |

- **One prompt revision.** The first version added a wrong section word 36 times (mostly
  "See" by default) and guessed 7 wrong cities. Describing each section, allowing no
  section, and asking for "unknown" unless certain brought that to 17 and 5.
- **Speed.** 1.8 to 1.9 s per rewrite once the model is loaded, with no failed rewrites.
- **Answers.** The 7 questions whose hit changed were answered once each way and graded by
  hand without knowing which was which: 4/7 correct with rewriting, 2/7 without. Gained:
  txupinazo, Bucherer, the Chisinau gift. Lost: clarete, where the model guessed Milan.
  This replaced the planned judge run on `hard` and `vague_test`, where no hit changed.
- **Decision: rewriting is part of the default system for now.** It met the three limits
  set beforehand (at least +3 fixed minus broken, `vague_test` no worse, 3 s or less).
  Like hybrid, this is a decision, not a code setting: pass `--rewrite` to
  `scripts.evaluate`, or a `QueryRewriter` to `RAGPipeline`.
- **How sure is it?** Not very. +3 is the minimum, 5 against 2 could be chance, and the
  gains are all on sets the prompt was revised on. `vague_test` showed no harm but had
  nothing to fix, since the baseline was already perfect there.
- **Known weak spots.** Rare local names still get a wrong city (Studentski grad → Zurich,
  clarete → Milan). The Sofia playground chunk now reaches the top 3, but the model still
  answers "Not in the guide.".

To repeat it: `python -m scripts.evaluate --retrieval-only --systems hybrid_city_detect
--rewrite --eval-set <set>`, then `python -m scripts.compare_retrieval BASE.json NEW.json`.

### Next

1. Stage 8.
2. If more prompt work is ever needed, a possible v8: v7's weak spot is answering "no" when the guide doesn't cover the
   question.

## Notes from 2026-12-20

Step 3 (more questions) is done, and prompt v7 was run on all three sets for both
systems.

### Question sets

- **Sizes.** `exact` has 30 questions, `hard` 32 (30 answerable). Both reach the ~30
  target from "Are there enough questions?" below.
- **New hard questions.** Two multi_city ones (Zurich S-Bahn, Bilbao → Pamplona) and
  three alias ones made from `sample_questions_claude.json` with the city renamed:
  Baile Átha Cliath (Dublin airport train), Zurigo (Uetliberg), Monaco di Baviera
  (Weißwurst). Dublin and Zurich had no alias question before.
- **Lessons from reviewing the exact-name questions** (add to the list in "Writing
  exact-name questions"):
  - The expected answer must say only what the guide says. "No, you can't dock at the
    cruise terminal" was an inference; under v7's "something not mentioned is not a no"
    a correct model would refuse.
  - When the guide contradicts itself (tram 28 runs Graça → Campo Ourique in one
    paragraph, Campo Ourique → Martim Moniz in another), write an answer that fits both.
  - A broad question on a common name ("What's on Amager?", 15 chunks) has many right
    answers; narrow it. But words like "airport" in the question let dense search find
    the chunk without the name, so the question stops separating systems.
  - Hit@3 only checks the section. An answer spread over two chunks (Pamplona bus + car,
    Studentski grad nightlife + discos) can be a hit and still come out partial.
  - A question whose answer is in two sections (Lisbon red line: Get in and Get around)
    is scored as a miss when only the other section's chunk is retrieved.

### Retrieval defaults (commit 54622c9)

- **The tuned settings are now the defaults** of `scripts.evaluate`: `--k-rrf 10`,
  question words dropped (`--no-drop-question-words` keeps them), and
  `DEFAULT_RERANKER = BAAI/bge-reranker-base` in `src/config.py`. Before, they had to be
  passed as flags. `HybridRetriever` and `RerankingRetriever` still default to
  `k_rrf=60` when built in code.
- **Why it mattered.** All v5 and v6 runs passed the flags; the first v7 runs
  (2026-12-19 and the first one on 2026-12-20) didn't, so they used k_rrf 60, no
  stopwords and MiniLM. Some of their "regressions" were the right chunk not being
  retrieved (Chisinau langos, Dublin buses). Those files are kept in
  `out/v7_default_retrieval/` and shouldn't be compared with anything. Before comparing
  runs, check `k_rrf`, `bm25.query_stopwords` and `reranker` in `out/hard_results.jsonl`.

### Prompt v7 (`--rules v7 --tag rules7`, tuned retrieval, new judge)

- **Hybrid v5 re-judged.** `hybrid_city_detect` v5 verdicts were from before the new
  judge; they are now re-judged (eval 0.812 → 0.781, hard 0.750 → 0.688). Old verdicts
  are in `out/old_judge/`. Both systems' v5 now use the new judge.
- **Scores:**

  | Set | hybrid | rerank |
  |---|---|---|
  | exact (30) | 0.750 | 0.817 |
  | hard (32) | 0.609 | 0.625 |
  | eval (48) | 0.740 (0.719 before the `is_refusal` fix) | 0.792 |

  No answer cites a chunk id (hybrid v5 did in 17% of eval answers).
- **v5 → v7, shared questions, judge:** hybrid eval 0.781 → 0.740, hard (24)
  0.688 → 0.688; rerank eval 0.760 → 0.792, hard 0.812 → 0.750.
- **Hand check of the 28 changed verdicts** (your grading standard):
  - About 12 are judge noise: similar answers graded differently, mostly true extras
    marked partial (Fado singer's black dress, contactless payment on the Bilbao bus,
    "not allowed but tolerated" for beer on the Copenhagen metro, which is the
    reference itself).
  - By hand, v5 and v7 are about even: hybrid eval 8 → 7.5 points on its changed
    questions, hybrid hard 1.5 → 1.5, rerank eval 5 → 8, rerank hard 5.5 → 4.
  - Real gains: fewer "No," + yes-fact contradictions (Malpensa on eval, Lisbon pass),
    fewer refusals on answerable questions (Sofia fast food, Munich beer), no ids.
  - Real losses: "No" on the Duomo question, which the guide doesn't cover (both systems
    on hard), against v7's own rule; rerank says Malpensa has no fixed fare although the
    €70 chunk was retrieved; hybrid says "Corso Vercelli is the longest shopping street";
    a garbled Copenhagen metro route; only S8 for the Munich airport S-Bahn.
- **Refusal gap (fixed 2026-12-26).** `is_refusal` missed "No, the guide
  excerpts do not (explicitly) state that …", so the hybrid eval Duomo answer, a correct
  refusal, was graded incorrect.
- **Hybrid vs rerank.** Rerank is ahead on all three sets (110 answers: about 0.75 vs
  0.70), but by a few answers per set: not enough by the standard in "Are there enough
  questions?". On retrieval they are tied except on `exact`. The new Dublin alias
  question is one where rerank drops the right chunk out of the top 3.

## Notes from 2026-12-18

Steps 2 (judge) and 4 (prompt v6) of the recommended order below were worked on today.
Step 3 (more questions) got a first batch.

### The judge (`JUDGE_RULES`, commits 3a6bb90 and 019ba54)

- **Why it disagreed.** On 55 answers that have both a hand label and a saved judge
  verdict, the old rules agreed 40 times (73%). The misses fell into three patterns:
  - The judge counted every clause of the reference as required. You grade an answer
    correct when the direct answer is right (Cricova: "no, same-day tours have no
    tasting" is enough).
  - It missed wrong statements that you mark down: an answer that opens with "No," and
    then gives the €70 fixed fare, "Not a museum", the Lisbon answer that contradicts
    itself.
  - "No, it's not explicitly stated in the guide…" was read as an answer, not a refusal.
- **What changed.**
  - Step 2 of the rules defines the *main point*: the direct answer to what is asked,
    one per part of a multi-part question. Missing supporting details is fine. Partial
    means the main point is right but something else is wrong (a false claim, a
    contradiction), or one part is missing or wrong, or only some items of a list are
    named. A detail is wrong only if it contradicts the reference or is clearly false,
    not because the reference doesn't mention it.
  - "What is X?" needs the kind of thing (a sculpture by Jeff Koons), not only its
    name: "Puppy." alone is partial. The Krakow example ("what is it called?") still
    covers name-only questions.
  - Four new examples, all with cities outside the guide set (Budapest, Vienna, Berlin,
    Chicago).
  - `is_refusal` now catches "No, it's not (explicitly) stated/mentioned in the guide…".
- **Labels fixed.** Munich industries (entry 187) and Copenhagen beer (entry 215) are now
  partial, in line with similar answers. "Puppy." stays partial on purpose.
- **Results.**
  - On the dev set (the 15 disagreements plus 15 answers the judge already got right),
    the new rules agree 24/30, against 15/30 for the old ones.
  - On the 53 re-judged `hybrid_rerank_city_detect` v5 answers, the new rules agree
    42/53 (79%), against 40/53 for the old ones. This is not a held-out test: the dev
    set was taken from these answers.
  - Agreement is now on a plateau around 80%. A change of ±1 on 30 answers is judge
    noise (the same answer can flip between runs), so more tuning on the dev set would
    mostly fit the prompt to it.
- **The held-out check** (done 2026-12-26 on 135 answers, see the notes above). The plan was: judge all 213 judge-graded hand labels with the
  old rules (from 31fa8c1) and the new ones, and compare agreement. 158 of those answers
  were never looked at while tuning. It takes about 3.5 hours per prompt on this
  machine (CPU only, about 60 s per verdict), so run it overnight.

### Are there enough questions?

- **For prompt changes like v6, yes.** Its main measure (answers citing chunk ids) is a
  count, not a judge verdict, and large score losses would still show.
- **For choosing hybrid vs hybrid + rerank on answer score, no.** On the 72 questions
  both systems answered, they got the same verdict on 57. Of the 15 where they differ,
  the reranker is better on 9 and hybrid on 6, which is coin-flip territory. To show
  that one system wins 65% of the questions where they differ, you need about 85 such
  questions: around 400 questions in all.
- **So decide mostly on retrieval.** Aim for about 30 answerable hard and 30 exact-name
  questions, compare hit@3 (seconds, no judge), and use answer scores only to check
  that the reranker doesn't make answers worse. If scores stay within noise, the two
  systems are about equal for users, and the choice comes down to retrieval quality
  versus the reranker's speed cost.

### Writing exact-name questions

- **Put the name in the question.** Retrieval only sees the question: the set tests that
  a rare string finds the chunk containing it. A name only in the expected answer tests
  meaning, which the hard and eval sets already cover.
- **Use the guide's exact spelling.** "Merriot" for Merrion Square matched nothing.
- **Prefer names that appear in few chunks.** "Merrion" appears in 13 Dublin chunks,
  mostly addresses, so it makes a weak test.
- **Keep the rest of the question plain.** "What are Mehrfahrtkarten?" is hard for dense
  search. Adding "punch cards" would let dense search find the chunk without the name.
- **Leave the city out when the name is unique enough.** Questions are not skipped for
  having no city: the pipeline asks for the city only when `needs_city()` is true, and
  that requires wording like "here", "in town", "the airport" or "the city centre".
  Without a city, retrieval searches every city, which is where exact names matter. The
  questions that separate the systems (A3247, Mehrfahrtkarten, Bucherer) name no city;
  "What is the Borsa Italiana in Milan?" is found at rank 1 by every system, because
  city detection leaves one Milan chunk with that name.
- **Make sure the answer needs the chunk**, not something guessable from the name
  ("artisanal" for gelato artigianale; "without industrial processing" needs the guide).
- **Check the `section`.** It must be the top-level section the answer is in (Borsa
  Italiana is in `Intro`, gelato in `Eat`). Retrieval is scored on it, and the schema
  test only covers `sample_questions*.json`.
- **Check new questions** with `--retrieval-only` before a full run.

### Prompt v6 (`--rules v6`, commit fab5998)

- **What changed.** Excerpts go to the model without chunk ids (`RAGPipeline
  excerpt_ids=False`). "Answer no and quote it" became "answer no and give the reason
  the excerpt gives". A new line asks to name the guide section when pointing to the
  source. Each answer now logs its `retrieved_ids`, and each run logs `cites_chunk_ids`,
  the share of answers that cite a chunk id.
- **Results** (`hybrid_rerank_city_detect`, new judge for both versions, shared
  questions only):

  | Set | v5 score | v6 score | Correct v5 → v6 | Answers citing ids v5 → v6 |
  |---|---|---|---|---|
  | eval (48) | 0.760 | 0.719 | 31 → 30 | 5 → 0 |
  | hard (24) | 0.812 | 0.771 | 18 → 18 | 0 → 0 |

- **Ids are gone.** The score drop is within noise, but the losses have a pattern:
  - "no" questions got worse, the risk expected from dropping "quote it". Malpensa fare
    and Bilbao surfing became "Not in the guide.", and San Fermín lost its "no".
  - The section line is over-applied. Almost every answer opens with "According to the
    guide's X section", often with the full path; sometimes the section is wrong
    ("Section 2 (Get around>On foot)" for the Puppy sculpture), and once it was the
    whole answer. It also breaks refusals: "Not in the guide. According to the guide's
    'Stay safe' section, …".
  - Gains: Copenhagen beer (right reason instead of the currency quote), Bilbao by car,
    the Malpensa €70 answer without the wrong "No", Puppy, Sofia.
- **Next: v7 = v6 without the section line.** Removing ids from the excerpts is what
  got ids to 0, so the citation instruction isn't needed for that, and it causes most of
  the new problems. v5 is already judged with the new rules to compare against.
- **Refusal gap.** "According to the guide's Pamplona section, no, there is no mention
  of Ernest Hemingway living in Pamplona." is a refusal that `is_refusal` misses (it
  doesn't allow a lead-in), so the judge graded it incorrect on an unanswerable
  question.
- **Files.** The old-judge v5 verdicts are kept in `out/old_judge/`;
  `out/judged_*rules5*` now hold new-judge verdicts. v5 was still the default prompt
  (v7 since 2026-12-26).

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
- **Answer prompt**: `QUESTION_RULES` is v7 (since 2026-12-26), which grew out of v5 of
  the 2026-12-08 prompt sweep. It answers partial matches, says "no" only
  when an excerpt says so, and otherwise replies exactly "Not in the guide.".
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

### Metadata filtering (on hold: query rewriting covers most of it)

- **Soft filter**: boost the detected city instead of excluding everything else
  (safer when detection is wrong).
- **multi_city questions**: detection currently gives up. Mentions like "heading to
  Sofia" or "Where should I go in Munich" could be resolved by the LLM, or by keeping
  the city closest to the question word.
- **Section filtering**: map "get from the airport" to *Get in*, "dish" to *Eat*.
  Try it as a boost, not a hard filter.

### Query rewriting (done 2026-12-26, see the notes above)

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
