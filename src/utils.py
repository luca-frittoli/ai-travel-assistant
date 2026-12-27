import re
import unicodedata

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, SHORT_TAIL_TOL
from src.static.city_aliases import CITY_ALTERNATIVE_NAMES


_CITY_PATTERNS = {
    city: re.compile(
        r"\b(?:" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r")\b"
    )
    for city, aliases in CITY_ALTERNATIVE_NAMES.items()
}


def chunk_words(
        extract: str, chunk_size: int=CHUNK_SIZE, chunk_overlap: int=CHUNK_OVERLAP, short_tail_tol: int=SHORT_TAIL_TOL
) -> list[str]:
    assert chunk_overlap < chunk_size, "chunk size must be greater than chunk overlap"
    out = []
    split_extract = extract.split()
    start = 0
    while start + chunk_size < len(split_extract):
        out.append(' '.join(split_extract[start:start+chunk_size]))
        start = start + chunk_size - chunk_overlap

    if len(split_extract) - start <= short_tail_tol:
        if len(out) > 0:
            out[-1] += ' ' + ' '.join(split_extract[start+chunk_overlap:])
        else:
            out.append(' ' + ' '.join(split_extract[start+chunk_overlap:]))
    else:
        out.append(' '.join(split_extract[start:]))
    return out

def find_cities(text: str) -> list[str]:
    """All cities mentioned in the text, in CITIES order."""
    text = text.lower()
    return [city for city, pattern in _CITY_PATTERNS.items() if pattern.search(text)]


def detect_city(text: str) -> str | None:
    """The city to filter on: only if exactly one city is mentioned, else None."""
    cities = find_cities(text)
    return cities[0] if len(cities) == 1 else None


# Words that can surround the city in a reply to ASK_CITY ("I'm in Lisbon", "Sorry, I meant Milan").
FILLER = {
  "i", "m", "am", "im", "in", "at", "it", "s", "is", "its", "the", "city", "of",
  "visiting", "going", "to", "sorry", "meant", "mean", "please",
}


def city_reply(text: str) -> str | None:
    """The city, if the text is only a city ("Copenhagen", "I'm in Lisbon"), else None.

    Used for replies to ASK_CITY. "Hotels in Lisbon" is None: it's a new question.
    """
    city = detect_city(text)
    if city is None:
        return None

    text = text.lower()
    pattern = _CITY_PATTERNS[city]
    remain = pattern.sub(" ", text)
    remain_words = set(tokenize(remain))
    if remain_words.issubset(FILLER):
        return city
    return None


# Wording that only makes sense if you know where the user is. Plain "the city" is
# left out on purpose: "the A3247 bus to the city" is answerable (A3247 means Bilbao).
_PLACE_DEPENDENT = re.compile(r"\b(?:here|in town|around town|the airport|the (?:city )?cent(?:re|er))\b")


def needs_city(question: str) -> bool:
    """True if the question can't be answered without knowing the city.

    That is: no city is mentioned, and the question uses wording that depends on where
    the user is ("here", "in town", "the airport", "the city centre"). Questions that name
    a landmark instead ("What is the Itsasmuseum?") don't need it: retrieval finds the city.
    """
    return not find_cities(question) and bool(_PLACE_DEPENDENT.search(question.lower()))


def tokenize(text: str) -> list[str]:
    """Casefold, strip accents, split on non-letters/digits. Used for both BM25 chunks and queries."""
    text = text.casefold()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))

    return re.findall(r"[^\W_]+", text)
