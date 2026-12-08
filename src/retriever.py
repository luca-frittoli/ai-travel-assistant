from typing import Protocol


class Retriever(Protocol):
    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        ...
