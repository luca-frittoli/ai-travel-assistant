"""Tests for src.utils.tokenize, the tokenizer shared by BM25 indexing and querying.

The same function runs on chunks and on queries, so most tests ask one thing:
does the way a traveller types a word give the same token as the guide's spelling?
"""
import pytest

from src.utils import tokenize


class TestBasics:
    def test_lowercases_and_splits_on_spaces(self):
        assert tokenize("Get Around Lisbon") == ["get", "around", "lisbon"]

    def test_empty_and_punctuation_only(self):
        assert tokenize("") == []
        assert tokenize("  !!! --- ...  ") == []

    def test_keeps_order_and_duplicates(self):
        # BM25 counts term frequency: dropping duplicates would lose that.
        assert tokenize("bus to the bus station") == ["bus", "to", "the", "bus", "station"]

    def test_newlines_and_tabs_are_separators(self):
        assert tokenize("Lisbon\nEat\tcheap") == ["lisbon", "eat", "cheap"]


class TestPunctuation:
    def test_breadcrumb_header_becomes_words(self):
        # Every chunk starts with a header like this: city and section names must be searchable.
        assert tokenize("Lisbon>Get in>By bus") == ["lisbon", "get", "in", "by", "bus"]

    def test_hyphen_splits(self):
        # A query for just "Gschnätzlets" should still match "Züri-Gschnätzlets".
        assert tokenize("Züri-Gschnätzlets") == ["zuri", "gschnatzlets"]

    def test_apostrophe_splits(self):
        assert tokenize("O'Donoghues") == ["o", "donoghues"]

    def test_trailing_punctuation_is_dropped(self):
        assert tokenize("Try the metro, then walk.") == ["try", "the", "metro", "then", "walk"]


class TestCodesAndNumbers:
    @pytest.mark.parametrize("text, expected", [
        ("A3247", ["a3247"]),             # Bilbao airport bus
        ("S8", ["s8"]),                   # Munich S-Bahn line
        ("D02 C671", ["d02", "c671"]),    # Dublin postcode
        ("M5", ["m5"]),                   # Milan metro line
    ])
    def test_letter_digit_codes_stay_one_token(self, text, expected):
        assert tokenize(text) == expected

    def test_currency_symbols_are_dropped(self):
        assert tokenize("€4 or 30 kr") == ["4", "or", "30", "kr"]

    def test_decimal_point_splits(self):
        # A deliberate choice: "4.5" becomes "4" and "5". Prices rarely appear in
        # queries, so a smarter number rule isn't worth it yet. Change this test if
        # you decide otherwise.
        assert tokenize("€4.5") == ["4", "5"]


class TestAccents:
    @pytest.mark.parametrize("text, expected", [
        ("Belém", ["belem"]),
        ("München", ["munchen"]),
        ("pastéis", ["pasteis"]),
        ("Hovedbanegården", ["hovedbanegarden"]),  # å decomposes into a + ring
        ("Ramón", ["ramon"]),
        ("ÉLYSÉE", ["elysee"]),                    # uppercase accented letters too
    ])
    def test_accents_are_stripped(self, text, expected):
        assert tokenize(text) == expected

    def test_query_without_accents_matches_chunk_with_accents(self):
        chunk = tokenize("Try the magnificent pastéis de nata at any pastry shop.")
        query = tokenize("Where are the best pasteis de nata?")
        assert {"pasteis", "de", "nata"} <= set(chunk) & set(query)


class TestLettersThatDontDecompose:
    """ø, æ and ß have no accent to strip: NFKD leaves them alone.

    A naive "keep only a-z0-9" rule applied after stripping accents would cut
    "Helsingør" into "helsing" + "r". Copenhagen and Munich chunks are full of these.
    """

    @pytest.mark.parametrize("text, expected", [
        ("Helsingør", ["helsingør"]),
        ("Fælledparken", ["fælledparken"]),
    ])
    def test_stay_one_token(self, text, expected):
        assert tokenize(text) == expected

    def test_eszett_matches_ss(self):
        # Munich chunks write "Bayerstraße", Zurich ones "Bahnhofstrasse"; travellers
        # type "strasse". str.casefold() maps ß to ss, str.lower() doesn't.
        assert tokenize("Bayerstraße") == ["bayerstrasse"]

    @pytest.mark.skip(reason="optional: decide whether ø -> o and æ -> ae (needs a small mapping table)")
    def test_scandinavian_letters_transliterated(self):
        # Travellers without a Danish keyboard type "Helsingor". Remove the skip
        # if you want this; it's a lookup table on top of NFKD.
        assert tokenize("Helsingør Fælledparken") == ["helsingor", "faelledparken"]
