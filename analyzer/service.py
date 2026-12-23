"""Turns model output and aspect keywords into results a shop can act on."""

from dataclasses import dataclass, field

from analyzer.aspects import ASPECTS, find_aspects
from analyzer.model import SentimentModel
from analyzer.text import Span, clauses

MOST_URGENT = 10

# A clause whose P(positive) is below this counts as a complaint. Hand-labelled sentences barely
# separate the values 0.3 to 0.7 (see `python -m training.aspect_scoring`), but higher values blame
# many more happy reviews: at 0.7 almost half of the 5-star reviews would get a "complaint".
COMPLAINT_BELOW = 0.5


@dataclass
class Mention:
    aspect: str
    opinion: str  # complaint, praise or neutral
    clause: Span


@dataclass
class ReviewResult:
    sentiment: str
    probabilities: dict[str, float]
    known_words: float
    mentions: list[Mention] = field(default_factory=list)

    def aspects_with(self, opinion: str) -> list[str]:
        """Aspects with this overall opinion, in the fixed order of ASPECTS.

        One complaint outweighs praise of the same aspect: "fits my hips but far too long" still
        needs somebody to look at the fit.
        """
        overall = {}
        for rank in ("neutral", "praise", "complaint"):
            overall |= {m.aspect: rank for m in self.mentions if m.opinion == rank}
        return [aspect for aspect in ASPECTS if overall.get(aspect) == opinion]


def clause_opinion(p_positive: float, mention: str) -> str:
    if mention == "fact":
        return "neutral"
    return "complaint" if mention == "defect" or p_positive < COMPLAINT_BELOW else "praise"


def analyze(model: SentimentModel, texts: list[str]) -> list[ReviewResult]:
    results = [ReviewResult(*prediction) for prediction in model.predict(texts)]

    # All clauses go through the model in one call, which is far faster than one call per clause.
    found = [
        (result, clause, aspects)
        for text, result in zip(texts, results)
        if result.sentiment != "unclear"
        for clause in clauses(text)
        if (aspects := find_aspects(clause.text))
    ]
    positive = model.probabilities([clause.text for _, clause, _ in found])[
        :, model.labels.index("positive")
    ]
    for (result, clause, aspects), p in zip(found, positive):
        for aspect, mention in aspects.items():
            opinion = clause_opinion(p, mention)
            result.mentions.append(Mention(aspect, opinion, clause))
    return results


def summarize(results: list[ReviewResult]) -> dict:
    """Sentiment counts, aspects ranked by complaints, and the reviews to read first."""
    counts = {"negative": 0, "mixed": 0, "positive": 0, "unclear": 0}
    for result in results:
        counts[result.sentiment] += 1

    aspects = []
    for key, name in ASPECTS.items():
        tally = {
            f"{opinion}_reviews": sum(key in result.aspects_with(opinion) for result in results)
            for opinion in ("complaint", "praise", "neutral")
        }
        if any(tally.values()):
            aspects.append({"aspect": key, "name": name, **tally})
    aspects.sort(key=lambda a: a["complaint_reviews"], reverse=True)

    unhappy = [i for i, r in enumerate(results) if r.sentiment in ("negative", "mixed")]
    unhappy.sort(key=lambda i: results[i].probabilities["negative"], reverse=True)
    return {
        "reviews": len(results),
        "sentiment_counts": counts,
        "aspects": aspects,
        "most_urgent": unhappy[:MOST_URGENT],
    }
