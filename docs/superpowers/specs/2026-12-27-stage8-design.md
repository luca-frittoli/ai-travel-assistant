# Stage 8 design: UI, then a framework rebuild

Approved 2026-12-27. Two independent parts, in this order. Each gets its own plan.

## Why

- 8a (UI): try and show the default system without the evaluation script.
- 8b (rebuild): learn what a RAG framework does for you, and what control it takes away.

## 8a: Streamlit chat page

- One shared function builds the default system (`hybrid_city_detect` with `--rewrite`,
  prompt v7, top 3 chunks). Today only `main()` in `scripts/evaluate.py` builds it.
- City menu: "Detect" (default) or one of the 10 cities. If the question names exactly one
  city, that city is used, for that question only. Otherwise the menu's city is used.
- When the pipeline replies `ASK_CITY`, the page shows a button per city and remembers the
  question. A button, or a typed reply that is only a city ("Copenhagen", "I'm in Lisbon"),
  asks the original question again with that city. Any other text is a new question, even
  if it names a city ("Hotels in Lisbon"). Once answered, the menu is set to that city, so
  follow-up questions keep using it.
- Apart from the menu's city, each question stands alone: no general chat memory.
- Under each answer: the city used, and the guide sections searched, with links. They are
  labelled "searched", not "cited": v7 answers don't say which chunk they used.
- Clear messages when Ollama isn't running, the model isn't pulled, or the index is missing.

## 8b: LlamaIndex rebuild (planned after 8a)

- Same system: same chunks, embedding model, prompts and settings. Use the framework's own
  parts wherever they exist.
- Sits beside the current code with the same `answer()` interface, so the evaluation script
  and the UI can run either version.
- Compare hit@3 on the 121 answerable questions (current: 113), lines of code, speed, and a
  small set of answers graded blind. No full judge run.
- Ends with a write-up: what disappeared, what needed a workaround, which version to keep.

## Approaches considered

- Rebuild as the same system (chosen by Luca): score differences come from the framework,
  but less code disappears.
- Rebuild the framework's way (its loading, splitting and defaults): more code disappears,
  but no way to tell which change moved the score.
- LlamaIndex over LangChain: more focused on retrieval.

## Not in Stage 8

Deployment, new cities, prompt tuning, metadata filtering.
