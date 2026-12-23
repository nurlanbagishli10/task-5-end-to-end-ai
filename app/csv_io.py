"""Reading whatever CSV a shop system exports, and writing a result file that is safe to open."""

import csv
import io
from collections import Counter
from dataclasses import dataclass

from analyzer.aspects import ASPECTS
from analyzer.service import ReviewResult
from app.limits import MAX_CSV_ROWS, MAX_TEXT_CHARS

DELIMITERS = [",", ";", "\t", "|"]
TEXT_COLUMN_NAMES = [
    "review text", "review", "text", "review body", "body", "comment", "comments", "feedback",
    "content", "message", "description",
]


class CsvError(ValueError):
    """The file cannot be used. The message is shown to the person who uploaded it."""


class TooManyRows(CsvError):
    pass


@dataclass
class ReviewTable:
    columns: list[str]
    rows: list[list[str]]
    text_column: str
    empty_rows: int
    shortened_rows: int

    @property
    def texts(self) -> list[str]:
        index = self.columns.index(self.text_column)
        return [row[index].strip()[:MAX_TEXT_CHARS] for row in self.rows]


def read_reviews(data: bytes, text_column: str | None = None) -> ReviewTable:
    content = _decode(data)
    if not content.strip():
        raise CsvError("The file is empty.")
    records = _parse(content, _guess_delimiter(content))
    header, body = records[0], records[1:]

    index = _find_text_column(header, body, text_column)
    if text_column is None and len(header[index].split()) > 4:
        # The "column name" is itself a sentence, so the file has no header row.
        body = records
        header = [f"column_{i + 1}" for i in range(len(header))]
    columns = _unique_names(header)

    rows = [_fit_to_width(row, len(columns)) for row in body]
    filled = [row for row in rows if row[index].strip()]
    if not filled:
        raise CsvError(f'Column "{columns[index]}" has no review text in it.')
    return ReviewTable(
        columns=columns,
        rows=filled,
        text_column=columns[index],
        empty_rows=len(rows) - len(filled),
        shortened_rows=sum(len(row[index].strip()) > MAX_TEXT_CHARS for row in filled),
    )


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]
    else:
        # cp1252 is what Excel writes on Western-language Windows.
        encodings = ["utf-8-sig", "cp1252"]
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text
    raise CsvError("This is not a readable text file. Save the sheet as CSV (UTF-8) and try again.")


def _guess_delimiter(content: str) -> str:
    """The delimiter that splits the header and the first rows into the same number of columns."""
    best, best_width = ",", 1
    for delimiter in DELIMITERS:
        reader = csv.reader(io.StringIO(content), delimiter=delimiter)
        try:
            widths = [len(row) for _, row in zip(range(20), reader) if row]
        except csv.Error:
            continue
        if widths and len(set(widths)) == 1 and widths[0] > best_width:
            best, best_width = delimiter, widths[0]
    if best_width > 1:
        return best
    # Ragged rows: trust the header line alone.
    header = content.lstrip().splitlines()[0]
    return max(DELIMITERS, key=header.count)


def _parse(content: str, delimiter: str) -> list[list[str]]:
    records = []
    try:
        for row in csv.reader(io.StringIO(content), delimiter=delimiter):
            if not any(cell.strip() for cell in row):
                continue
            records.append(row)
            if len(records) > MAX_CSV_ROWS + 1:
                raise TooManyRows(
                    f"The file has more than {MAX_CSV_ROWS:,} rows. Split it into smaller files."
                )
    except csv.Error as error:
        raise CsvError(f"The file is not valid CSV: {error}.") from error
    width = len(records[0])
    if width == 1:
        # One column whose texts contain unquoted commas: put each line back together.
        records = [[delimiter.join(row)] for row in records]
    return records


def _find_text_column(header: list[str], body: list[list[str]], wanted: str | None) -> int:
    names = [" ".join(name.lower().replace("_", " ").split()) for name in header]
    if wanted:
        key = " ".join(wanted.lower().replace("_", " ").split())
        if key not in names:
            raise CsvError(f'There is no column "{wanted}". Columns found: {", ".join(header)[:300]}.')
        return names.index(key)
    for candidate in TEXT_COLUMN_NAMES:
        if candidate in names:
            return names.index(candidate)

    # No familiar name: take the column with the most words, as long as it reads like text.
    sample = body[:200] or [header]
    average_words = [
        sum(len(row[i].split()) for row in sample if i < len(row)) / len(sample)
        for i in range(len(header))
    ]
    index = max(range(len(header)), key=average_words.__getitem__)
    if average_words[index] < 2:
        raise CsvError(
            "No column looks like review text. Name the column that holds it "
            f'(text_column). Columns found: {", ".join(header)[:300]}.'
        )
    return index


def _unique_names(header: list[str]) -> list[str]:
    seen, result = Counter(), []
    for i, name in enumerate(header):
        name = name.strip() or f"column_{i + 1}"
        seen[name] += 1
        result.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return result


def _fit_to_width(row: list[str], width: int) -> list[str]:
    return (row + [""] * width)[:width]


def write_results(table: ReviewTable, results: list[ReviewResult]) -> str:
    """The uploaded columns followed by the analysis, one line per analysed review."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    added = ["sentiment", "probability_negative", "probability_mixed", "probability_positive"]
    added += ["complaints", "praise"]
    writer.writerow([_harmless(name) for name in table.columns] + added)
    for row, result in zip(table.rows, results):
        p = result.probabilities
        writer.writerow(
            [_harmless(cell) for cell in row]
            + [result.sentiment, *(f"{p[k]:.3f}" for k in ("negative", "mixed", "positive"))]
            + [
                "; ".join(ASPECTS[a] for a in result.aspects_with(opinion))
                for opinion in ("complaint", "praise")
            ]
        )
    return out.getvalue()


def _harmless(cell: str) -> str:
    """Stop a spreadsheet from running a customer's text as a formula.

    Excel and Google Sheets execute cells that start with these characters. A leading apostrophe
    makes them plain text. Ordinary numbers such as -5 are left alone.
    """
    if cell.lstrip(" ").startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        try:
            float(cell)
        except ValueError:
            return "'" + cell
    return cell
