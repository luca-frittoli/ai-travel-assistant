"""The chat page's logic, kept out of app.py so it can be tested without Streamlit."""
from dataclasses import dataclass
from ollama import ResponseError

from src.config import DEFAULT_LLM
from src.utils import city_reply, detect_city


@dataclass
class Turn:
    question: str          # what to ask the pipeline
    city: str | None       # the city to pass with it, if any
    is_city_reply: bool    # True if the user was answering ASK_CITY


def next_turn(text: str, pending: str | None, picked_city: str | None) -> Turn:
    """What to ask the pipeline, given what the user just sent.

    pending: the question that got ASK_CITY, if it's still unanswered.
    picked_city: the menu's city, or None for "Detect".
    City used: a reply to ASK_CITY, then the one city named in the text, then the menu's.
    """
    city_used = city_reply(text)
    if pending is not None and city_used is not None:
        return Turn(pending, city_used, True)
    else:
        city = detect_city(text) or picked_city
        return Turn(text, city, False)


def sources(retrieved: list[tuple[float, dict]]) -> list[tuple[str, str]]:
    """(label, url) of each guide section: best first, without repeats.

    Labels look like "Zurich > See". Parentheses in urls are percent-encoded, so they
    don't break Markdown links.
    """
    out = []
    for (_, chunk) in retrieved:
        source = (" > ".join([chunk["city"]] + chunk["path"]), chunk["url"].replace("(", "%28").replace(")", "%29"))
        if source not in out:
            out.append(source)
    return out


def plain_dollars(text: str) -> str:
    """Escape "$", or Streamlit shows the text between two of them as a formula."""
    return text.replace("$", r"\$")


def error_message(error: Exception) -> str | None:
    """What the user should do about a known error, or None if it's unexpected.

    Known: Ollama not running, model not pulled (404), index not built.
    """
    if isinstance(error, ConnectionError):
        return "Ollama isn't running. Start it with `ollama serve`, then ask again."
    if isinstance(error, ResponseError) and error.status_code == 404:
        return f"The model isn't downloaded. Download it with `ollama pull {DEFAULT_LLM}`, then ask again."
    if isinstance(error, FileNotFoundError):
        return (
            "The index isn't built. Run the following commands:\n"
            "```\n"
            "python -m scripts.get_guides\n"
            "python -m scripts.chunk_guides\n"
            "python -m scripts.chunk_guides_fixed\n"
            "python -m scripts.embedding\n"
            "```\n"
            "The LlamaIndex version also needs its own index:\n"
            "```\n"
            "python -m scripts.build_llamaindex\n"
            "```\n"
        )
    return None
