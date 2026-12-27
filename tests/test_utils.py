import pytest
from src.utils import city_reply, detect_city, needs_city

@pytest.mark.parametrize("text, expected", [
    ("How do I get from the airport to Lisboa?", "Lisbon"),
    ("Best beer halls in München", "Munich"),
    ("Is Munich more expensive than Zurich?", None),         # two cities
    ("How do I get from the airport to the centre?", None),  # no city
    ("Things to do in Milano", "Milan"),
    ("Where can I eat pintxos in Bilbo?", "Bilbao"),
])
def test_detect_city(text, expected):
    assert detect_city(text) == expected


@pytest.mark.parametrize("question", [
    "Can I drink a beer on the metro here?",
    "Where can I get free wifi in town?",
    "What are the cheap ways of getting around town?",
    "How do I get from the airport to the city centre by metro?",
    "Where in the centre can I refill my water bottle?",
    "Which bus goes to the city center?",
    "WHAT IS THE SIGNATURE DISH HERE?",
])
def test_needs_city_when_the_place_depends_on_where_you_are(question):
    assert needs_city(question)


@pytest.mark.parametrize("question", [
    "Can I drink a beer on the metro here in Copenhagen?",      # city named
    "How do I get from the airport to Lisboa?",                 # alias named
    "Is Munich more expensive than Zurich here?",               # two cities: still not ambiguous about place
    "What is the Itsasmuseum and where is it?",                 # a landmark identifies the city
    "Is there a fixed taxi fare from Malpensa into the city?",  # only Milan has Malpensa
    "How much does the A3247 bus to the city cost?",            # plain "the city" doesn't trigger
    "Where is there a good view?",                              # "where" is not "here"
    "Is the old town worth a visit?",                           # "town" alone doesn't trigger
])
def test_no_city_needed(question):
    assert not needs_city(question)


@pytest.mark.parametrize("text, city", [
    ("Copenhagen", "Copenhagen"),
    ("copenhagen?", "Copenhagen"),
    ("I'm in København!", "Copenhagen"),
    ("Monaco di Baviera", "Munich"),
    ("Hotels in Lisbon", None),            # a new question that names a city
    ("Lisbon hotels", None),               # starts with a city, but it's a new question
    ("Where can I eat in Lisbon?", None),
    ("Lisbon or Milan", None),             # two cities
    ("Paris", None),                       # no guide for it
    ("", None),
])
def test_city_reply(text, city):
    assert city_reply(text) == city
