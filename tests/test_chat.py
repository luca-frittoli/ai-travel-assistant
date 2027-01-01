"""Tests for src.chat: the chat page's logic, without Streamlit."""
import ollama
import pytest

from src.chat import Turn, error_message, next_turn, plain_dollars, sources

HERE = "Can I drink on the metro here?"


def chunk(url, path, city="Zurich"):
    return (0.5, {"id": "x", "city": city, "path": path, "url": url, "text": ""})


@pytest.mark.parametrize("text, pending, picked, expected", [
    ("Beer in Munich?", None, None, Turn("Beer in Munich?", "Munich", False)),
    ("Beer in Munich?", None, "Milan", Turn("Beer in Munich?", "Munich", False)),  # named beats menu
    ("Lisbon or Dublin?", None, None, Turn("Lisbon or Dublin?", None, False)),
    ("Lisbon or Dublin?", None, "Milan", Turn("Lisbon or Dublin?", "Milan", False)),
    ("Any markets?", None, "Milan", Turn("Any markets?", "Milan", False)),
    ("Copenhagen", HERE, None, Turn(HERE, "Copenhagen", True)),
    ("Copenhagen", HERE, "Milan", Turn(HERE, "Copenhagen", True)),      # the reply wins
    ("Hotels in Lisbon", HERE, None, Turn("Hotels in Lisbon", "Lisbon", False)),
    ("Copenhagen", None, None, Turn("Copenhagen", "Copenhagen", False)),  # nothing pending
])
def test_next_turn(text, pending, picked, expected):
    assert next_turn(text, pending, picked) == expected


def test_sources_are_unique_and_in_order():
    see = "https://en.wikivoyage.org/wiki/Zurich#See"
    eat = "https://en.wikivoyage.org/wiki/Zurich#Eat"
    assert sources([chunk(see, ["See"]), chunk(eat, ["Eat"]), chunk(see, ["See"])]) == [
        ("Zurich > See", see), ("Zurich > Eat", eat)]


def test_sections_that_share_a_url_are_both_listed():
    url = "https://en.wikivoyage.org/wiki/Lisbon#By_car"
    retrieved = [chunk(url, ["Get in", "By car"], "Lisbon"), chunk(url, ["Get around", "By car"], "Lisbon")]
    assert sources(retrieved) == [
        ("Lisbon > Get in > By car", url), ("Lisbon > Get around > By car", url)]


def test_source_links_escape_parentheses():
    url = "https://en.wikivoyage.org/wiki/Zurich#Kreis_4_(Langstrasse)"
    assert sources([chunk(url, ["See", "Kreis 4 (Langstrasse)"])]) == [
        ("Zurich > See > Kreis 4 (Langstrasse)",
         "https://en.wikivoyage.org/wiki/Zurich#Kreis_4_%28Langstrasse%29")]


def test_plain_dollars():
    assert plain_dollars("$5 or $10") == r"\$5 or \$10"


def test_error_messages_say_what_to_do():
    assert "ollama serve" in error_message(ConnectionError("no"))
    assert "ollama pull llama3.2" in error_message(ollama.ResponseError("model not found", 404))
    assert "python -m scripts.embedding" in error_message(FileNotFoundError("chunks.json"))
    assert "python -m scripts.build_llamaindex" in error_message(FileNotFoundError("docstore.json"))


def test_unknown_errors_are_not_hidden():
    assert error_message(ollama.ResponseError("boom", 500)) is None
    assert error_message(KeyError("x")) is None
