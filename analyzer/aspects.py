"""What a clause is about: a plain keyword list per aspect, readable and editable by anyone.

A second list holds phrases that name a defect by themselves ("too small", "see-through"). They
count as a complaint even when the sentiment model is unsure, because the model learned from star
ratings of whole reviews and often sees such facts inside happy reviews.

A third rule recognises plain facts about the customer's size ("I ordered a medium"). They mention
size without judging it.
"""

import re

from analyzer.text import straighten_quotes

ASPECTS = {
    "fit_size": "Fit and size",
    "fabric_quality": "Fabric and quality",
    "colour_print": "Colour and print",
    "price": "Price",
    "comfort": "Comfort",
    "look": "Look and style",
}

# Every entry is a regular expression matched at word boundaries, case-insensitive.
_KEYWORDS = {
    "fit_size": [
        r"fits?(?! the bill)", r"fitted", r"fitting", r"siz(?:e|es|ed|ing)", r"small(?:er)?", r"large(?:r)?",
        r"big(?:ger)?", r"huge(?! fan)", r"tight(?:er)?", r"loose", r"roomy", r"baggy", r"boxy", r"snug",
        r"oversized", r"narrow", r"length", r"(?:too|so|very|bit|little|kind of) (?:short|long|wide|low)",
        r"short(?:er)?", r"longer", r"tts", r"true to size", r"waist", r"waistband", r"hips?",
        r"armholes?", r"swimming in", r"tent", r"bust", r"chest",
    ],
    "fabric_quality": [
        r"fabrics?", r"materials?", r"yarn", r"sturdy", r"substantial", r"quality", r"cotton", r"polyester", r"wool", r"silk", r"linen",
        r"cashmere", r"lining", r"liner", r"seams?", r"stitch(?:es|ing|ed)?", r"zippers?", r"buttons?",
        r"threads?", r"threadbare", r"well[- ]made", r"poorly (?:made|constructed|manufactured)",
        r"workmanship", r"thin", r"thick", r"light ?weight", r"lightweight", r"flimsy", r"sheer",
        r"see[- ]through", r"transparent", r"opaque", r"stretch(?:y|es|ed)?", r"shr[iua]nk\w*",
        r"pill(?:s|ed|ing)", r"snag\w*", r"holes?", r"tears?", r"torn", r"ripp?(?:ed|s)", r"frayed",
        r"fell apart", r"falls? apart", r"falling apart", r"wash(?:es|ed|ing)?", r"wrinkl\w*",
        r"faded", r"cheaply", r"(?:looks?|feels?|felt|looked) (?:very |so |really |a bit )?cheap",
    ],
    "colour_print": [
        r"colou?r(?:s|ed|ful)?", r"prints?", r"printed", r"patterns?", r"stripes?", r"shades?",
        r"hues?", r"vibrant", r"faded",
    ],
    "price": [
        r"pric(?:e|es|ed|ey|y)", r"cost(?:s|ly)?", r"expensive", r"overpriced", r"money", r"sale",
        r"worth (?:it|the)", r"afford(?:able)?", r"bargain", r"discount\w*", r"\$ ?\d+",
    ],
    "comfort": [
        r"comfort(?:able|ably|y)?", r"comfy", r"uncomfortable", r"soft(?:er|est|ness)?", r"cozy",
        r"cosy", r"coziness", r"itch(?:y|es|ing)?", r"scratch(?:y|es)?", r"irritat\w*", r"breathable",
        r"feels (?:good|great|nice|amazing)",
    ],
    "look": [
        r"flatter(?:ing|s|ed)?", r"unflattering", r"cute(?:r|st)?", r"beautiful(?:ly)?", r"pretty",
        r"gorgeous", r"stunning", r"lovely", r"elegant", r"classy", r"chic", r"ugly", r"hideous",
        r"frumpy", r"styl(?:e|es|ish)", r"designs?", r"silhouette", r"shape(?:less)?",
        r"look(?:s|ed)?", r"pregnant", r"maternity",
    ],
}

_DEFECTS = {
    "fit_size": [
        r"(?:too|so|way|very|really|extremely) (?:small|large|big|tight|loose|short|long|wide|low|boxy|baggy|narrow)",
        r"(?:runs?|running|ran|fits?) (?:\w+ )?(?:small|large|big|short|tight)", r"huge(?! fan)",
        r"swimming in", r"did(?:n't| not) fit", r"does(?:n't| not) fit",
    ],
    "fabric_quality": [
        r"see[- ]through", r"flimsy", r"threadbare", r"shr[iua]nk\w*", r"pill(?:s|ed|ing)", r"holes?",
        r"torn", r"ripped", r"snag\w*", r"falls? apart", r"fell apart", r"falling apart", r"too (?:thin|sheer)",
        r"poorly (?:made|constructed|manufactured)", r"stretch(?:es|ed)? out", r"broken",
        r"(?:looks?|feels?|felt|looked) (?:very |so |really |a bit )?cheap",
    ],
    "colour_print": [r"washed[- ]out", r"faded", r"colou?rs? (?:bleeds?|bled|ran|runs|transferred)"],
    "price": [r"overpriced", r"too (?:expensive|pricey)", r"(?:not|isn't|wasn't|never) (?:\w+ )?worth"],
    "comfort": [r"uncomfortable", r"itchy", r"scratchy", r"irritat\w*"],
    "look": [
        r"unflattering", r"(?:not|isn't|wasn't|aren't|weren't) (?:\w+ )?flattering", r"ugly", r"hideous",
        r"frumpy", r"shapeless", r"pregnant", r"maternity",
    ],
}

# "not see-through", "would have been too small", "worried it might shrink": the defect is denied or
# only imagined, so it must not count as one. "and", "so" and "because" end the reach of the denial:
# in "not flattering and too small" the size is still a defect.
_DENIED = re.compile(
    r"\b(?:not|no|never|isn't|wasn't|aren't|doesn't|didn't|don't|without|would have been|would be|might|worried)"
    r"\b(?: (?!(?:and|so|because)\b)\w+){0,4} $",
    re.IGNORECASE,
)


_SIZE_FACT = re.compile(
    r"\b(?:i|i'm|i am)\b.*\b(?:order(?:ed|ing)?|bought|purchased?|got|chose|wear|went with|sized?|exchange)\b",
    re.IGNORECASE,
)
_SIZE_JUDGED = re.compile(r"\b(?:fit|fits|perfect\w*|great|true to|tts|right)\b", re.IGNORECASE)


def _compile(patterns: dict[str, list[str]]) -> dict[str, re.Pattern]:
    # Lookarounds instead of \b, because "$40" does not start with a word character.
    return {
        aspect: re.compile(r"(?<!\w)(?:" + "|".join(words) + r")(?!\w)", re.IGNORECASE)
        for aspect, words in patterns.items()
    }


_KEYWORD_PATTERNS = _compile(_KEYWORDS)
_DEFECT_PATTERNS = _compile(_DEFECTS)


def find_aspects(clause: str) -> dict[str, str]:
    """Aspects mentioned in the clause, each with how it is mentioned.

    "defect": a defect is named outright. "fact": the customer's size without a judgement.
    "opinion": anything else, for the sentiment model to decide.
    """
    clause = straighten_quotes(clause)
    found = {}
    for aspect, pattern in _KEYWORD_PATTERNS.items():
        if any(
            not _DENIED.search(clause[: match.start()])
            for match in _DEFECT_PATTERNS[aspect].finditer(clause)
        ):
            found[aspect] = "defect"
        elif pattern.search(clause):
            is_fact = _SIZE_FACT.search(clause) and not _SIZE_JUDGED.search(clause)
            found[aspect] = "fact" if aspect == "fit_size" and is_fact else "opinion"
    return found
