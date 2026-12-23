import csv
import io

import pytest

from app import limits


def upload(client, content: bytes, query: str = "", **form):
    return client.post(f"/api/analyze/csv{query}", files={"file": ("r.csv", content, "text/csv")}, data=form)


def test_health_and_page(client):
    assert client.get("/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200
    assert "default-src 'self'" in page.headers["content-security-policy"]


def test_model_info_shows_metrics_and_limitations(client):
    info = client.get("/api/model").json()
    assert set(info["test_metrics"]["per_class"]) == {"negative", "mixed", "positive"}
    assert info["limitations"]


def test_analyze_returns_positions_in_the_returned_text(client):
    body = client.post("/api/analyze", json={"text": "  Terrible fabric, it ripped.  "}).json()
    assert body["sentiment"] == "negative"
    assert body["complaints"] == ["fabric_quality"]
    assert [body["text"][w["start"] : w["end"]] for w in body["words"]] == ["Terrible", "fabric", "it", "ripped"]


@pytest.mark.parametrize(
    "payload", [{}, {"text": ""}, {"text": "   "}, {"text": 5}, {"text": "a" * (limits.MAX_TEXT_CHARS + 1)}]
)
def test_bad_text_is_rejected(client, payload):
    assert client.post("/api/analyze", json=payload).status_code == 422


def test_validation_errors_do_not_repeat_the_review(client):
    response = client.post("/api/analyze/batch", json={"reviews": ["fine", "secret " * 1000]})
    assert response.status_code == 422
    assert "secret" not in response.text


def test_batch_keeps_order_and_counts(client):
    body = client.post("/api/analyze/batch", json={"reviews": ["I love it!", "Awful, I returned it."]}).json()
    assert [r["sentiment"] for r in body["reviews"]] == ["positive", "negative"]
    assert body["summary"]["sentiment_counts"]["negative"] == 1
    assert body["summary"]["most_urgent"] == [1]


def test_batch_size_limits(client):
    assert client.post("/api/analyze/batch", json={"reviews": []}).status_code == 422
    too_many = ["ok"] * (limits.MAX_JSON_REVIEWS + 1)
    assert client.post("/api/analyze/batch", json={"reviews": too_many}).status_code == 422


def test_csv_summary_and_download(client):
    content = b"id,review\n7,I love it!\n8,\n9,=Awful. It runs small.\n"
    body = upload(client, content).json()
    assert body["text_column"] == "review"
    assert body["empty_rows"] == 1
    assert body["summary"]["reviews"] == 2

    response = upload(client, content, "?format=csv")
    assert "attachment" in response.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert [row["id"] for row in rows] == ["7", "9"]
    assert rows[1]["review"].startswith("'=")
    assert "Fit and size" in rows[1]["complaints"]


def test_csv_errors(client):
    assert client.post("/api/analyze/csv").status_code == 422
    missing = upload(client, b"id,review\n1,good dress\n", text_column="nope")
    assert missing.status_code == 400
    assert "Columns found: id, review" in missing.json()["detail"]
    assert upload(client, b"review\n" + b"good dress\n" * (limits.MAX_CSV_ROWS + 1)).status_code == 413
    assert upload(client, b"a" * (limits.MAX_CSV_BYTES + 1)).status_code == 413


def test_oversized_body_without_content_length_is_stopped(client):
    chunks = (b"x" * 1024 * 1024 for _ in range(8))
    response = client.post("/api/analyze", content=chunks)
    assert response.status_code == 413
