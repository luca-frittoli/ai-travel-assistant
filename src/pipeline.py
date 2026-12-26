from dataclasses import dataclass

from src.LLMCaller import LLMCaller
from src.config import ASK_CITY, EXCERPT_IDS, QUESTION_RULES
from src.retriever import Retriever
from src.utils import detect_city, needs_city


@dataclass
class RAGResult:
    answer: str
    retrieved: list[tuple[float, dict]]
    city: str | None          # the city actually used to filter, if any

class RAGPipeline:
    def __init__(self, retriever: Retriever, caller: LLMCaller,
                 k: int = 3, detect_city_flag: bool = False, ask_city_flag: bool = False,
                 question_rules: str = QUESTION_RULES, excerpt_ids: bool = EXCERPT_IDS):
        self.retriever = retriever
        self.caller = caller
        self.k = k
        self.detect_city_flag = detect_city_flag
        self.ask_city_flag = ask_city_flag  # reply ASK_CITY when the question needs a city we don't know
        self.question_rules = question_rules
        self.excerpt_ids = excerpt_ids      # False: send chunk text only, so the model can't cite ids

    def answer(self, question: str, city: str | None = None) -> RAGResult:
        city, retrieved = self.retrieve_chunks(city, question)
        if self.ask_city_flag and city is None and needs_city(question):
            # still retrieved above, so hit rates stay comparable with other runs
            return RAGResult(answer=ASK_CITY, retrieved=retrieved, city=None)
        answer = self.caller.ask_llm(question, system=self.question_rules + self.format_excerpts(retrieved))

        return RAGResult(
            answer=answer,
            retrieved=retrieved,
            city=city
        )

    def format_excerpts(self, retrieved: list[tuple[float, dict]]) -> str:
        if self.excerpt_ids:
            return "".join(f"{chunk['id']}: {chunk['text']}\n" for _, chunk in retrieved)
        # The text starts with its section path (City>Section), which is what answers should cite.
        return "\n".join(f"{chunk['text']}\n" for _, chunk in retrieved)

    def retrieve_chunks(self, city, question):
        if city is None and self.detect_city_flag:
            city = detect_city(question)  # returns None if no single match
        retrieved = self.retriever.search(question, k=self.k, city=city)
        return city, retrieved