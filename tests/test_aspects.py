import pytest

from analyzer.aspects import find_aspects
from analyzer.service import Mention, ReviewResult, analyze, clause_opinion, summarize
from analyzer.text import Span


@pytest.mark.parametrize(
    "clause, aspect, mention",
    [
        ("it runs small", "fit_size", "defect"),
        ("true to size", "fit_size", "opinion"),
        ("it would have been too small", "fit_size", "opinion"),
        ("without being clingy or too tight", "fit_size", "opinion"),
        ("not flattering and too small", "fit_size", "defect"),
        ("i ordered my usual medium size", "fit_size", "fact"),
        ("i ordered a small and it fits", "fit_size", "opinion"),
        ("the material is see-through", "fabric_quality", "defect"),
        ("not see-through at all", "fabric_quality", "opinion"),
        ("it isn\u2019t worth the money", "price", "defect"),
        ("paid $40 for it", "price", "opinion"),
        ("very itchy", "comfort", "defect"),
        ("not flattering", "look", "defect"),
        ("the color faded", "colour_print", "defect"),
    ],
)
def test_aspect_and_kind_of_mention(clause, aspect, mention):
    assert find_aspects(clause)[aspect] == mention


def test_keywords_match_whole_words_only():
    # "smaller" is a size word; "fitness" and "colorado" are not aspects.
    assert find_aspects("my fitness class in colorado") == {}


def test_named_defect_is_a_complaint_even_in_a_happy_clause():
    assert clause_opinion(0.95, "defect") == "complaint"
    assert clause_opinion(0.95, "opinion") == "praise"
    assert clause_opinion(0.2, "opinion") == "complaint"
    assert clause_opinion(0.2, "fact") == "neutral"


def test_one_complaint_outweighs_praise_of_the_same_aspect():
    clause = Span(0, 1, "x")
    result = ReviewResult("mixed", {}, 1.0, [Mention("fit_size", o, clause) for o in ("complaint", "praise")])
    assert result.aspects_with("complaint") == ["fit_size"]
    assert result.aspects_with("praise") == []


def test_mixed_review_gets_separate_opinions(model):
    result = analyze(model, ["The color is gorgeous, but it runs small and the fabric is itchy."])[0]
    assert "colour_print" in result.aspects_with("praise")
    assert {"fit_size", "comfort"} <= set(result.aspects_with("complaint"))


def test_summary_ranks_complaints_and_urgent_reviews(model):
    texts = [
        "I love this dress, it is perfect.",
        "Horrible. It runs small and I returned it.",
        "Way too small, very disappointed. The worst.",
        "Parça çox keyfiyyətsizdir, pulumu geri istəyirəm.",
    ]
    summary = summarize(analyze(model, texts))
    assert summary["sentiment_counts"]["unclear"] == 1
    assert summary["aspects"][0]["aspect"] == "fit_size"
    assert summary["aspects"][0]["complaint_reviews"] == 2
    assert set(summary["most_urgent"]) == {1, 2}
