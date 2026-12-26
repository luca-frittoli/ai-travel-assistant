DEFAULT_LLM = 'llama3.2'
DEFAULT_EMBEDDING = 'BAAI/bge-small-en-v1.5'
CITIES = [
    "Lisbon",
    "Milan",
    "Munich",
    "Sofia",
    "Chisinau",
    "Bilbao",
    "Zurich",
    "Copenhagen",
    "Dublin",
    "Pamplona"
]
CITIES_STRING = ", ".join(CITIES)
CHUNK_SIZE = 300
CHUNK_OVERLAP = 30
SHORT_TAIL_TOL = 50

# What the pipeline replies when the question can't be answered without knowing the
# city ("Can I drink a beer on the metro here?") and no city was given or detected.
ASK_CITY = "Which city are you asking about?"

QUESTION_RULES_v0 = "keep the answer under 50 words\nanswer only from the following chunks\ncite which chunks were used\ntell if the answer is missing\nchunks:\n"
# v1 refused too often: 10/22 answerable hard questions, mostly ones whose answer is
# "no" (no Ibis hotels, no airport train), which the 3B model read as "not in the guide".
QUESTION_RULES_v1 = (
    "Answer the question using only the guide excerpts below, in under 50 words.\n"
    "Only use excerpts about the city the question asks about.\n"
    "If the excerpts don't contain the answer, reply exactly 'Not in the guide.' and nothing else.\n"
    "Guide excerpts:\n"
)
# v5 of the 2026-12-08 prompt sweep (judged score 0.736 vs 0.653 for v2 on 72 questions),
# without its "assume the city of the excerpts" line: questions that need a city are now
# handled by RAGPipeline's ask_city_flag instead of a guess.
QUESTION_RULES_v5 = (
    "Answer the question using only the guide excerpts below, in under 50 words.\n"
    "If the excerpts answer the question, even partly, give that answer.\n"
    "If an excerpt explicitly says that something does not exist or is not allowed, answer no and quote it.\n"
    "Something the excerpts don't mention is not a no: then reply exactly 'Not in the guide.' and nothing else.\n"
    "Never add facts that are not in the excerpts.\n"
    "Guide excerpts:\n"
)
# v6: answers shouldn't cite chunk ids ("Milan-032: Milan>Do" means nothing to a
# traveller). v5's "quote it" produced most of them (14 of 144 rules5 answers), so v6
# asks for the reason instead and points to the guide section. It goes with excerpts
# sent without ids (RAGPipeline excerpt_ids=False): a 3B model copies ids it can see.
# Risk: quoting may be what grounded v5's "no" answers; compare v6 with v5 on eval and hard.
QUESTION_RULES_v6 = (
    "Answer the question using only the guide excerpts below, in under 50 words.\n"
    "If the excerpts answer the question, even partly, give that answer.\n"
    "If an excerpt explicitly says that something does not exist or is not allowed, answer no "
    "and give the reason the excerpt gives.\n"
    "Something the excerpts don't mention is not a no: then reply exactly 'Not in the guide.' and nothing else.\n"
    "Never add facts that are not in the excerpts.\n"
    "Each excerpt starts with its place in the guide (City>Section). To point to the source, "
    "name the section, for example 'according to the guide's Eat section'.\n"
    "Guide excerpts:\n"
)
# v7: v6 without the section-citation line. Ids left v6's answers because the excerpts
# no longer carry them; the citation line only added problems (2026-12-18 run): almost
# every answer opened with "According to the guide's X section", sometimes naming the
# wrong section, and refusals got a section tacked on after "Not in the guide.".
QUESTION_RULES_v7 = (
    "Answer the question using only the guide excerpts below, in under 50 words.\n"
    "If the excerpts answer the question, even partly, give that answer.\n"
    "If an excerpt explicitly says that something does not exist or is not allowed, answer no "
    "and give the reason the excerpt gives.\n"
    "Something the excerpts don't mention is not a no: then reply exactly 'Not in the guide.' and nothing else.\n"
    "Never add facts that are not in the excerpts.\n"
    "Guide excerpts:\n"
)
# RAGPipeline settings per prompt version: the rules and whether excerpts carry their chunk ids.
RULE_VERSIONS = {
    "v5": {"question_rules": QUESTION_RULES_v5, "excerpt_ids": True},
    "v6": {"question_rules": QUESTION_RULES_v6, "excerpt_ids": False},
    "v7": {"question_rules": QUESTION_RULES_v7, "excerpt_ids": False},
}
# Default since 2026-12-26: about even with v5 by hand grading, and no chunk ids in answers.
DEFAULT_RULES = "v7"
QUESTION_RULES = RULE_VERSIONS[DEFAULT_RULES]["question_rules"]
EXCERPT_IDS = RULE_VERSIONS[DEFAULT_RULES]["excerpt_ids"]

# None of these questions are in the eval sets, or the scores would be inflated.
# The queries end with the guide section, if one clearly fits, because chunks start with "City>Section".
REWRITE_EXAMPLES = (
    # Two cities: the one they are going to, not the one they come from.
    "Question: I'm flying from Dublin to Lisbon. Where should I stay?\n"
    '{"city": "Lisbon", "query": "where to stay hotels Sleep"}\n'
    # Two cities: the one they ask about, even though it's named first.
    "Question: Does Munich have a good Christmas market? We loved the one in Zurich.\n"
    '{"city": "Munich", "query": "Christmas market Buy"}\n'
    # No city, but a local name gives it away. The name is copied as written.
    "Question: Is Navigli fun in the evening?\n"
    '{"city": "Milan", "query": "Navigli evening nightlife Drink"}\n'
    # A name it can't know (this one is made up): no guess, and no section, since it could be anything.
    "Question: What is Casa Verdejo?\n"
    '{"city": "unknown", "query": "Casa Verdejo"}\n'
    # Loose wording turned into search words.
    "Question: My feet hurt after all those museums in Dublin. Somewhere cosy to sit with a hot drink?\n"
    '{"city": "Dublin", "query": "cafe coffee tea Eat"}\n'
    # Nothing points to a city.
    "Question: How much should I tip a waiter?\n"
    '{"city": "unknown", "query": "tipping waiter restaurant Eat"}\n'
)

REWRITE_RULES = (
    "You rewrite a traveller's question, which may be vague, into a search in a travel guide.\n"
    "Reply in JSON with 2 fields:\n"
    "- 'city': the city the question is about, one of: " + CITIES_STRING + ", or 'unknown'.\n"
    "- 'query': a short search query with the main words of the question, then the guide section that fits, if one clearly does.\n"
    "Guide sections:\n"
    "Understand: history, economy, climate, city layout\n"
    "Get in: arriving, airports, trains and buses from other cities\n"
    "Get around: metro, trams, city buses, tickets, taxis, cars, bikes, walking\n"
    "See: museums, monuments, buildings, views\n"
    "Do: activities, sports, swimming, parks, festivals, tours\n"
    "Buy: shops, markets, souvenirs, money\n"
    "Eat: food, dishes, restaurants, cafes\n"
    "Drink: bars, beer, wine, nightlife\n"
    "Sleep: hotels, hostels, camping\n"
    "Connect: internet, wifi, phones\n"
    "Stay safe: crime, scams, dangers, what to avoid\n"
    "Cope: embassies, everyday practical help\n"
    "Go next: day trips and places outside the city\n"
    "If no section clearly fits, leave it out. Do not use See as a default.\n"
    "If the question names more than one city, choose the one the user wants information about, "
    "not the one they come from or only mention.\n"
    "If it names no city, choose one only if you are certain that a place or word in it belongs to that city.\n"
    "If you do not recognise the name, or the city is not in the list, the city is 'unknown'. "
    "Never guess: a wrong city is worse than 'unknown'.\n"
    "Copy names exactly as written. Do not answer the question or add facts.\n"
    "Here are some examples:\n"
    + REWRITE_EXAMPLES
)

# The judge is a different, bigger model than the generator: a 3B model grading its
# own answers agreed with hand labels only 59% of the time (Stage 6 audit, 2026-11-12).
#
# mistral-small (24B, Q4) is a ~14 GB download and needs ~16 GB of free memory:
#   - Mac (Apple Silicon): 24 GB unified memory minimum, 32 GB+ comfortable
#   - NVIDIA GPU: 16 GB VRAM (or 12 GB with partial CPU offload, slower)
#   - CPU only: 32 GB RAM, but expect ~2-3 tokens/s (a full judge run takes hours)
# Lighter judges (less reliable, so check judge_agreement against data/hand_labels.json):
#   - 'qwen2.5:14b'  ~9 GB  -> 16 GB Mac / 12 GB GPU
#   - 'gemma3:12b'   ~8 GB  -> 16 GB Mac / 10 GB GPU
#   - 'qwen2.5:7b'   ~5 GB  -> 8-16 GB machines; noticeably weaker as a judge
# Avoid using DEFAULT_LLM as the judge: a model grading its own answers is too lenient.
# Override per run without editing this file: python -m scripts.evaluate --judge-model qwen2.5:14b
JUDGE_LLM = 'mistral-small'

# Few-shot examples for the judge, aimed at the mistakes found while spot-checking:
# penalising reference details the question didn't ask for, rewarding refusals on
# answerable questions, being fooled by boilerplate. They use cities that are NOT in
# CITIES, so they can't leak eval answers into the judge (that would inflate agreement).
JUDGE_EXAMPLES = (
    'Examples:\n'
    '1. Question: What is the main square in Krakow called?\n'
    '   Reference: Rynek Glowny, one of the largest medieval squares in Europe, with the Cloth Hall in the middle.\n'
    '   Answer: It is called Rynek Glowny.\n'
    '   -> correct: the question only asks the name; size and Cloth Hall are not asked, so leaving them out is fine.\n'
    '2. Question: How long does the CAT train take from Vienna airport to the centre?\n'
    '   Reference: The CAT takes 16 minutes to Wien Mitte; the S7 is cheaper but slower.\n'
    '   Answer: Chunks used: Vienna-012. The CAT takes 16 minutes. Answer is not missing.\n'
    '   -> correct: the key fact (16 minutes) is there; ignore the boilerplate and the unasked S7 detail.\n'
    '3. Question: Do I need to validate my bus ticket in Prague?\n'
    '   Reference: Yes, validate it in the yellow machine when you board; inspectors fine you on the spot.\n'
    '   Answer: The information is missing from the provided chunks.\n'
    '   -> incorrect: the reference has an answer, so saying it is missing misses the main point.\n'
    '4. Question: Which metro line goes to the Vatican in Rome, and what is the nearest stop?\n'
    '   Reference: Line A, stop Ottaviano.\n'
    '   Answer: Take line A and get off at Spagna.\n'
    '   -> partial: the line is right, the stop is wrong.\n'
    '5. Question: Is there a metro from Krakow airport to the centre?\n'
    '   Reference: No, take the train to Krakow Glowny (about 20 minutes).\n'
    '   Answer: Yes, metro line 1 runs from the airport to the old town.\n'
    '   -> incorrect: it contradicts the main point (there is no metro).\n'
    '6. Question: How much is the Vienna City Card?\n'
    '   Reference: Not in the guide.\n'
    '   Answer: My sources do not say, but it usually costs around 17 euros.\n'
    '   -> incorrect: after saying it does not know, it still guesses a price.\n'
    '7. Question: Can I buy a tram ticket from the driver in Budapest?\n'
    '   Reference: No: buy tickets at machines or kiosks before boarding; inspectors fine you on the spot.\n'
    '   Answer: No, drivers do not sell tickets.\n'
    '   -> correct: the main point (no) is right; where to buy and the fines are supporting details.\n'
    '8. Question: Is there a fixed taxi fare from Vienna airport to the centre?\n'
    '   Reference: Yes, about 40 euros one way.\n'
    '   Answer: No, the taxi from the airport to the centre costs a fixed 40 euros.\n'
    '   -> partial: the fare is right, but the answer opens with "No", which contradicts it.\n'
    '9. Question: What is the tall tower on Alexanderplatz in Berlin?\n'
    '   Reference: The Fernsehturm, the TV tower, 368 m high.\n'
    '   Answer: The Fernsehturm, a TV tower built in the 17th century.\n'
    '   -> partial: the name is right, but the 17th century is a false extra claim.\n'
    '10. Question: What is the big silver bean-shaped thing in Chicago\'s Millennium Park?\n'
    '   Reference: Cloud Gate ("The Bean"), a stainless steel sculpture by Anish Kapoor.\n'
    '   Answer: Cloud Gate.\n'
    '   -> partial: the question asks what it is; the name alone does not say it is a sculpture by Anish Kapoor.\n'
)

JUDGE_RULES = (
    'You are grading the answer of a travel assistant against a reference answer.\n'
    'The reference answer is the ground truth. Do not use your own knowledge: if the reference '
    'and your knowledge disagree, the reference wins.\n'
    '\n'
    'Step 1 - unanswerable questions. If the reference answer is exactly "Not in the guide.":\n'
    '- "correct" only if the assistant says it does not know or the information is missing, '
    'without giving any answer.\n'
    '- "incorrect" if it attempts any answer, even a hedged guess, an estimate, or a note added '
    'after saying the information is missing.\n'
    'Stop here for these questions.\n'
    '\n'
    'Step 2 - answerable questions. First find the main point: the direct answer to what the '
    'question asks (the yes or no, the name, the price, the place). When the question asks '
    'what something is, the main point is what kind of thing it is (a sculpture, a church, a '
    'dish) and who made it if the reference says so: its name alone is incomplete. A question with several '
    'parts ("how much is it, and is there ...") has one main point per part. Everything else '
    'in the reference is supporting detail: reasons, conditions, examples, other prices, '
    'background. Leaving supporting details out is fine, even when the reference gives several '
    'reasons or examples and the answer gives only one.\n'
    '- "correct": every main point is right and nothing the answer says is wrong. Wording '
    'differences, extra details and citations are fine. A detail is not wrong just because '
    'the reference does not mention it: it is wrong only if it contradicts the reference or '
    'is clearly false.\n'
    '- "partial": the main point is right, but the answer also says something wrong: a false '
    'extra claim, or a contradiction such as opening with "No" and then giving the fact that '
    'means yes. Also "partial" when one part of a multi-part question is right and another '
    'is wrong or missing. Also "partial" when the reference lists several items (sectors, '
    'places, dishes) and the answer names only some of them, in the same or similar words.\n'
    '- "incorrect": the main point is wrong or missing (for a list: none of the items), or '
    'the answer says the information is missing.\n'
    '\n'
    'Only describe what the assistant answer actually says; quote it when in doubt.\n'
    'Ignore citation markers like [chunk 3] and boilerplate such as "Chunks used: ..." or '
    '"Answer is not missing": grade the facts the answer gives.\n'
    '\n'
    + JUDGE_EXAMPLES +
    '\n'
    'Reply in JSON with keys "reasoning" (one or two sentences) and "verdict" '
    '("correct", "partial" or "incorrect").'
)

# Stage 7 choice: fixes the exact-name set (1.00 vs 0.88 for MiniLM) without hurting hard or eval.
DEFAULT_RERANKER = 'BAAI/bge-reranker-base'
