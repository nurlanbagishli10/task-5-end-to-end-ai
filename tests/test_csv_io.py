import csv
import io

import pytest

from analyzer.service import ReviewResult
from app.csv_io import CsvError, TooManyRows, read_reviews, write_results
from app.limits import MAX_CSV_ROWS, MAX_TEXT_CHARS

HAPPY = ReviewResult("positive", {"negative": 0.1, "mixed": 0.1, "positive": 0.8}, 1.0)


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiters(delimiter):
    content = f'id{delimiter}Review Text\n1{delimiter}"Nice, soft; warm"\n2{delimiter}Too small\n'
    table = read_reviews(content.encode())
    assert table.text_column == "Review Text"
    assert table.texts == ["Nice, soft; warm", "Too small"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_encodings(encoding):
    assert read_reviews("review\nTrès jolie café dress\n".encode(encoding)).texts == ["Très jolie café dress"]


def test_quoted_line_breaks_and_windows_line_ends():
    table = read_reviews(b'review,stars\r\n"Two\r\nlines",5\r\nOne line,1\r\n')
    assert len(table.texts) == 2


def test_unknown_column_name_falls_back_to_the_wordiest_column():
    table = read_reviews(b"sku,was_sagt_sie\nA1,the fabric is thin and it tore\nA2,I love this one a lot\n")
    assert table.text_column == "was_sagt_sie"


def test_named_column_wins_and_ignores_case():
    content = b"review,Staff Note\ngood dress,call her back\n"
    assert read_reviews(content, "staff_note").texts == ["call her back"]
    with pytest.raises(CsvError, match="review, Staff Note"):
        read_reviews(content, "missing")


def test_file_without_header_keeps_its_first_review():
    table = read_reviews(b"I love this dress so much\nThe zipper broke on day one\n")
    assert table.texts == ["I love this dress so much", "The zipper broke on day one"]
    assert table.columns == ["column_1"]


def test_unquoted_commas_in_a_single_column():
    table = read_reviews(b"review\nNice dress, love it, really\nToo small\n")
    assert table.texts == ["Nice dress, love it, really", "Too small"]


def test_empty_rows_are_skipped_and_short_rows_padded():
    table = read_reviews(b"review,stars\nGood dress,5\n,3\nBad dress\n")
    assert table.texts == ["Good dress", "Bad dress"]
    assert table.empty_rows == 1
    assert table.rows[1] == ["Bad dress", ""]


def test_repeated_and_missing_column_names():
    assert read_reviews(b"review,x,x,\ngood one,1,2,3\n").columns == ["review", "x", "x_2", "column_4"]


def test_long_reviews_are_shortened_and_counted():
    table = read_reviews(b"review\n" + b"soft " * 2000 + b"\n")
    assert table.shortened_rows == 1
    assert len(table.texts[0]) == MAX_TEXT_CHARS


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "empty"),
        (b"  \n \n", "empty"),
        (b"\x89PNG\r\n\x1a\n\x00\x00\x00\r", "not a readable text file"),
        (b"review,stars\n", "no review text"),
        (b"id,stars\n1,5\n2,3\n", "No column looks like review text"),
    ],
)
def test_unusable_files_explain_themselves(data, message):
    with pytest.raises(CsvError, match=message):
        read_reviews(data)


def test_row_limit():
    fits = b"review\n" + b"good dress\n" * MAX_CSV_ROWS
    assert len(read_reviews(fits).texts) == MAX_CSV_ROWS
    with pytest.raises(TooManyRows):
        read_reviews(fits + b"one more\n")


def test_export_disarms_formulas_but_keeps_numbers():
    dangerous = ['=HYPERLINK("http://x")', "+1+1|cmd", "@SUM(A1)", "-2+3", " =1+1", "\t=1"]
    content = io.StringIO()
    writer = csv.writer(content)
    writer.writerow(["=review", "balance"])
    writer.writerows([text, "-5.5"] for text in dangerous)
    table = read_reviews(content.getvalue().encode(), "=review")

    rows = list(csv.reader(io.StringIO(write_results(table, [HAPPY] * len(dangerous)))))
    assert rows[0][0] == "'=review"
    assert [row[0] for row in rows[1:]] == ["'" + text for text in dangerous]
    assert all(row[1] == "-5.5" and row[2] == "positive" for row in rows[1:])
