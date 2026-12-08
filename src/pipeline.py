from dataclasses import dataclass

from src.LLMCaller import LLMCaller
from src.config import ASK_CITY, QUESTION_RULES
from src.retriever import Retriever
from src.utils import detect_city, needs_city


@dataclass
class RAGResult:
    answer: str
    retrieved: list[tuple[float, dict]]
    city: str | None          # the city actually used to filter, if any

class RAGPipeline:
    def __init__(self, retriever: Retriever, caller: LLMCaller,
                 k: int = 3, detect_city_flag: bool = False, ask_city_flag: bool = False):
        self.retriever = retriever
        self.caller = caller
        self.k = k
        self.detect_city_flag = detect_city_flag
        self.ask_city_flag = ask_city_flag  # reply ASK_CITY when the question needs a city we don't know

    def answer(self, question: str, city: str | None = None) -> RAGResult:
        city, retrieved = self.retrieve_chunks(city, question)
        if self.ask_city_flag and city is None and needs_city(question):
            # still retrieved above, so hit rates stay comparable with other runs
            return RAGResult(answer=ASK_CITY, retrieved=retrieved, city=None)
        question_rules = QUESTION_RULES
        for _, chunk in retrieved:
            question_rules += f"{chunk['id']}: {chunk['text']}\n"
        answer = self.caller.ask_llm(question, system=question_rules)

        return RAGResult(
            answer=answer,
            retrieved=retrieved,
            city=city
        )

    def retrieve_chunks(self, city, question):
        if city is None and self.detect_city_flag:
            city = detect_city(question)  # returns None if no single match
        retrieved = self.retriever.search(question, k=self.k, city=city)
        return city, retrieved