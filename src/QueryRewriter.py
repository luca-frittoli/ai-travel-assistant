import dataclasses
import json
import time

from src.LLMCaller import LLMCaller
from src.config import REWRITE_RULES, CITIES

ELIGIBLE_CITIES = CITIES + ["unknown"]

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "enum": ELIGIBLE_CITIES},
        "query": {"type": "string"}
    },
    "required": ["query", "city"],
}

@dataclasses.dataclass
class Rewrite:
    query: str
    city: str | None


def parse_rewritten_query(raw: str) -> Rewrite:
    """Turn the rewriter's raw text into a Rewrite.

    - Accepts a bare JSON object, a JSON object inside ```json ... ``` fences,
      or a JSON object surrounded by extra prose.
    - "city" must match a name in CITIES exactly. Any other text, including "unknown",
      becomes None and the query is kept.
    - Raises ValueError if there is no JSON object with a "city", if "city" isn't text,
      or if "query" is missing, isn't text or is blank.
    """
    decoder = json.JSONDecoder()
    obj = None
    # Try every "{" in turn: prose before the JSON may itself contain braces.
    start = raw.find("{")
    while start != -1:
        try:
            candidate, _ = decoder.raw_decode(raw, start)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(candidate, dict) and "city" in candidate:
                obj = candidate
                break
        start = raw.find("{", start + 1)

    if obj is None:
        raise ValueError("no JSON object with a city found in rewriter output")

    city = obj["city"]
    if not isinstance(city, str):
        raise ValueError(f"city {city!r} is invalid")

    query = obj.get("query")
    if not isinstance(query, str) or len(query.strip()) == 0:
        raise ValueError(f"query {query!r} is invalid")
    return Rewrite(
        query=query.strip(),
        city=city if city in CITIES else None
    )


class QueryRewriter:
    def __init__(self, caller: LLMCaller):
        self.caller = caller
        self.log = {}
        self.seconds = []

    def rewrite(self, question: str) -> Rewrite | None:
        if question in self.log:  # failures are stored as None, so don't use .get()
            return self.log[question]
        start = time.perf_counter()
        raw = self.caller.ask_llm(
            prompt=question,
            system=REWRITE_RULES,
            format=REWRITE_SCHEMA,
            options={"temperature": 0, "num_predict": 100}
        )
        self.seconds.append(time.perf_counter() - start)
        try:
            rewritten_query = parse_rewritten_query(raw)
        except ValueError:
            rewritten_query = None

        self.log[question] = rewritten_query
        return rewritten_query


