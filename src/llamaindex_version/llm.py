
import time
from typing import Literal

from llama_index.core.llms import ChatMessage
from llama_index.core.prompts import ChatPromptTemplate
from llama_index.llms.ollama import Ollama

from src.QueryRewriter import ELIGIBLE_CITIES, Rewrite
from src.config import DEFAULT_LLM, REWRITE_RULES

from pydantic import BaseModel


class LlamaIndexCaller:
    def __init__(
            self,
            model_name: str | None = None,
            llm: Ollama | None = None,
    ):
        if llm is not None:
            self.llm = llm
        else:
            self.llm = Ollama(
                model=model_name if model_name else DEFAULT_LLM,
                context_window=4096,
                request_timeout=600
            )
        self.model_name = self.llm.model

    def ask_llm(self, prompt: str, system: str = None) -> str:
        messages = []
        if system is not None:
            messages.append(ChatMessage(role='system', content=system))
        messages.append(ChatMessage(role='user', content=prompt))
        return self.llm.chat(messages=messages).message.content


class RewriteOutput(BaseModel):
    city: Literal[tuple(ELIGIBLE_CITIES)]
    query: str


class LlamaIndexRewriter:
    def __init__(
            self,
            model_name: str | None = None,
            llm: Ollama | None = None,
    ):
        if llm is not None:
            self.llm = llm
        else:
            self.llm = Ollama(
                model=model_name if model_name else DEFAULT_LLM,
                context_window=4096,
                request_timeout=600,
                temperature=0,
                additional_kwargs={"num_predict": 100},
            )
        self.model_name = self.llm.model
        self.log = {}
        self.seconds = []

    def rewrite(self, question: str) -> Rewrite | None:
        if question in self.log:  # failures are stored as None, so don't use .get()
            return self.log[question]
        prompt = ChatPromptTemplate.from_messages([
            ("system", "{rules}"),
            ("user", "{question}"),
        ])

        start = time.perf_counter()
        try:
            output = self.llm.structured_predict(
                output_cls=RewriteOutput,
                prompt=prompt,
                rules=REWRITE_RULES,
                question=question
            )
            query = output.query.strip()
            if query == '':
                raise ValueError("blank query")
            rewritten_query = Rewrite(query=query, city=output.city if output.city != 'unknown' else None)
        except ValueError:
            rewritten_query = None
        self.seconds.append(time.perf_counter() - start)
        self.log[question] = rewritten_query
        return rewritten_query