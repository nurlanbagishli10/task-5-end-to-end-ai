"""Limits that keep one request from exhausting a small free-tier server."""

MAX_TEXT_CHARS = 5_000
MAX_JSON_REVIEWS = 1_000
MAX_CSV_ROWS = 5_000
MAX_CSV_BYTES = 5 * 1024 * 1024
# A little above the CSV limit, because a form upload wraps the file in extra bytes.
MAX_BODY_BYTES = 6 * 1024 * 1024
