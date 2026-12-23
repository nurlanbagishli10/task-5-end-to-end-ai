"""Start the real server, time it over HTTP, and write reports/latency.json (Linux only).

Run from the project root:  python -m training.benchmark
"""

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path

from training.data import ROOT, SEED, load_reviews, split_by_product

PORT = 8765


def post(path: str, payload: dict) -> float:
    """Milliseconds from connecting to having read the whole answer."""
    body = json.dumps(payload)
    started = time.perf_counter()
    connection = HTTPConnection("127.0.0.1", PORT, timeout=120)
    connection.request("POST", path, body, {"Content-Type": "application/json"})
    response = connection.getresponse()
    response.read()
    connection.close()
    assert response.status == 200, response.status
    return (time.perf_counter() - started) * 1000


def wait_until_healthy() -> None:
    for _ in range(600):
        try:
            connection = HTTPConnection("127.0.0.1", PORT, timeout=1)
            connection.request("GET", "/health")
            if connection.getresponse().status == 200:
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("The server did not start.")


def memory_mb(pid: int, field: str) -> int:
    """VmRSS is the memory in use now, VmHWM the highest it has been."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(field):
            return round(int(line.split()[1]) / 1024)
    raise KeyError(field)


def main() -> None:
    _, test = split_by_product(load_reviews())
    texts = list(test["text"].sample(1200, random_state=SEED))
    singles, batch = texts[:200], texts[200:]

    started = time.perf_counter()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT), "--log-level", "warning"],
        env=os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        cwd=ROOT,
    )
    try:
        wait_until_healthy()
        startup = time.perf_counter() - started
        idle = memory_mb(server.pid, "VmRSS")
        post("/api/analyze", {"text": singles[0]})  # warm-up, not counted
        times = [post("/api/analyze", {"text": text}) for text in singles]
        batch_times = [post("/api/analyze/batch", {"reviews": batch}) for _ in range(5)]
        report = {
            "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} shared CPU cores",
            "startup_seconds": round(startup, 1),
            "single_review_ms": {
                "requests": len(times),
                "p50": round(statistics.median(times), 1),
                "p95": round(statistics.quantiles(times, n=20)[18], 1),
            },
            "batch_1000_reviews_seconds": {
                "runs": len(batch_times),
                "median": round(statistics.median(batch_times) / 1000, 2),
                "slowest": round(max(batch_times) / 1000, 2),
            },
            "memory_mb": {"idle": idle, "peak": memory_mb(server.pid, "VmHWM")},
        }
    finally:
        server.terminate()
        server.wait()
    (ROOT / "reports" / "latency.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
