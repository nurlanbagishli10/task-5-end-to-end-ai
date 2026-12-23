"""Request and response shapes. FastAPI validates against them and builds the API docs from them."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from analyzer.aspects import ASPECTS
from analyzer.service import ReviewResult
from app.limits import MAX_JSON_REVIEWS, MAX_TEXT_CHARS

ReviewText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_CHARS)
]
Sentiment = Literal["negative", "mixed", "positive", "unclear"]


class AnalyzeRequest(BaseModel):
    text: ReviewText


class BatchRequest(BaseModel):
    reviews: list[ReviewText] = Field(min_length=1, max_length=MAX_JSON_REVIEWS)


class MentionOut(BaseModel):
    aspect: str
    name: str
    opinion: Literal["complaint", "praise", "neutral"]
    clause: str


class Review(BaseModel):
    sentiment: Sentiment
    probabilities: dict[str, float]
    known_words: float = Field(description="Share of the words that the model saw in training")
    complaints: list[str]
    praise: list[str]
    mentions: list[MentionOut]

    @classmethod
    def from_result(cls, result: ReviewResult) -> "Review":
        return cls(
            sentiment=result.sentiment,
            probabilities={k: round(v, 4) for k, v in result.probabilities.items()},
            known_words=round(result.known_words, 3),
            complaints=result.aspects_with("complaint"),
            praise=result.aspects_with("praise"),
            mentions=[
                MentionOut(
                    aspect=m.aspect, name=ASPECTS[m.aspect], opinion=m.opinion, clause=m.clause.text
                )
                for m in result.mentions
            ],
        )


class WordOut(BaseModel):
    start: int
    end: int
    weight: float


class AnalyzeResponse(Review):
    text: str = Field(description="The analysed text; word positions refer to it")
    words: list[WordOut] = Field(
        description="Each word's push towards positive (above zero) or negative (below zero)"
    )


class AspectCount(BaseModel):
    aspect: str
    name: str
    complaint_reviews: int
    praise_reviews: int
    neutral_reviews: int


class Summary(BaseModel):
    reviews: int
    sentiment_counts: dict[str, int]
    aspects: list[AspectCount]
    most_urgent: list[int] = Field(description="Positions in `reviews`, most unhappy first")


class BatchReview(Review):
    text: str


class BatchResponse(BaseModel):
    summary: Summary
    reviews: list[BatchReview]


class CsvResponse(BatchResponse):
    text_column: str
    empty_rows: int
    shortened_rows: int
