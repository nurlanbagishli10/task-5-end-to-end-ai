"""FastAPI application. Start it with:  uvicorn app.main:app"""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.formparsers import MultiPartParser

from analyzer.model import SentimentModel
from analyzer.service import analyze, summarize
from app import limits
from app.csv_io import CsvError, TooManyRows, read_reviews, write_results
from app.schemas import (
    AnalyzeRequest, AnalyzeResponse, BatchRequest, BatchResponse, BatchReview, CsvResponse, Review,
    WordOut,
)

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"

LIMITATIONS = [
    "Trained on English reviews of women's clothing from one shop. Other products, shops and "
    "languages are outside what it learned.",
    "Sarcasm is often read literally, and so are softened phrases such as \"not bad\".",
    "The mixed class (3-star reviews) is the least reliable of the three.",
    "Aspects come from a keyword list, so unusual wording is missed.",
]

# Uploads are never written to disk. Starlette would move files above 1 MB to a temporary file, so
# its in-memory limit is raised to the largest body accepted below.
MultiPartParser.spool_max_size = limits.MAX_BODY_BYTES


class BodySizeLimit:
    """Rejects bodies above the limit while they arrive, before anything parses them."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            return await self.app(scope, receive, send)

        declared = dict(scope["headers"]).get(b"content-length", b"0")
        size, messages = 0, []
        too_large = declared.isdigit() and int(declared) > self.max_bytes
        # Counting as well covers clients that send no Content-Length or a false one.
        while not too_large:
            message = await receive()
            messages.append(message)
            size += len(message.get("body", b""))
            too_large = size > self.max_bytes
            if not message.get("more_body", False):
                break
        if too_large:
            megabytes = self.max_bytes // (1024 * 1024)
            response = JSONResponse({"detail": f"The request is larger than {megabytes} MB."}, 413)
            return await response(scope, receive, send)

        async def replay():
            return messages.pop(0) if messages else await receive()

        return await self.app(scope, replay, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading here, not on the first request, makes a broken model stop the deployment at once.
    app.state.model = SentimentModel()
    report = json.loads((ROOT / "reports" / "test_metrics.json").read_text(encoding="utf-8"))
    app.state.metrics = report["model"]
    yield


app = FastAPI(
    title="Loose Threads",
    description="Finds the unhappy clothing reviews and what they are unhappy about.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(BodySizeLimit, max_bytes=limits.MAX_BODY_BYTES)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    # FastAPI's default answer repeats the rejected input. Reviews are private, so it is left out.
    details = [{k: e[k] for k in ("type", "loc", "msg")} for e in error.errors()]
    return JSONResponse({"detail": jsonable_encoder(details)}, status_code=422)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/model")
def model_info(request: Request) -> dict:
    info = request.app.state.model.info
    return {
        "version": info["version"],
        "model": info["model"],
        "labels": info["labels"],
        "training_reviews": info["training_reviews"],
        "test_metrics": request.app.state.metrics,
        "limitations": LIMITATIONS,
        "limits": {
            "text_characters": limits.MAX_TEXT_CHARS,
            "json_reviews": limits.MAX_JSON_REVIEWS,
            "csv_rows": limits.MAX_CSV_ROWS,
            "csv_bytes": limits.MAX_CSV_BYTES,
        },
    }


# The endpoints below are plain `def`: the work is CPU-bound, so FastAPI runs them in a thread and
# /health keeps answering during a large batch.


@app.post("/api/analyze")
def analyze_one(body: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    model = request.app.state.model
    result = analyze(model, [body.text])[0]
    words = [
        WordOut(start=w.span.start, end=w.span.end, weight=round(w.weight, 4))
        for w in model.explain(body.text)
    ]
    return AnalyzeResponse(
        **Review.from_result(result).model_dump(), text=body.text, words=words
    )


def batch_response(texts: list[str], results) -> dict:
    reviews = [
        BatchReview(text=text, **Review.from_result(result).model_dump())
        for text, result in zip(texts, results)
    ]
    return {"summary": summarize(results), "reviews": reviews}


@app.post("/api/analyze/batch")
def analyze_batch(body: BatchRequest, request: Request) -> BatchResponse:
    results = analyze(request.app.state.model, body.reviews)
    return BatchResponse(**batch_response(body.reviews, results))


@app.post("/api/analyze/csv", response_model=CsvResponse)
def analyze_csv(
    request: Request,
    file: Annotated[UploadFile, File(description="CSV with one review per row")],
    text_column: Annotated[str | None, Form(description="Guessed when left out")] = None,
    format: Literal["json", "csv"] = "json",
):
    """Summary and rows as JSON, or with `?format=csv` the uploaded table plus result columns."""
    data = file.file.read(limits.MAX_CSV_BYTES + 1)
    if len(data) > limits.MAX_CSV_BYTES:
        raise HTTPException(413, f"The file is larger than {limits.MAX_CSV_BYTES // 1024**2} MB.")
    try:
        table = read_reviews(data, text_column or None)
    except TooManyRows as error:
        raise HTTPException(413, str(error)) from error
    except CsvError as error:
        raise HTTPException(400, str(error)) from error

    results = analyze(request.app.state.model, table.texts)
    if format == "csv":
        return Response(
            # The byte-order mark makes Excel read the file as UTF-8.
            write_results(table, results).encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="reviews-analysed.csv"'},
        )
    return CsvResponse(
        **batch_response(table.texts, results),
        text_column=table.text_column,
        empty_rows=table.empty_rows,
        shortened_rows=table.shortened_rows,
    )


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    # The page needs nothing from other hosts; this header makes the browser enforce that.
    return FileResponse(
        STATIC / "index.html",
        headers={
            "Content-Security-Policy": "default-src 'self'; base-uri 'none'",
            "X-Content-Type-Options": "nosniff",
        },
    )


app.mount("/static", StaticFiles(directory=STATIC), name="static")
