FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    # One maths thread: free plans give a fraction of a CPU, and more threads only cost memory.
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Numeric id 1000, which Hugging Face Spaces also uses.
RUN useradd --uid 1000 --no-create-home web
USER web

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request as r; r.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4)"

# The platform chooses the port through $PORT. `exec` lets uvicorn receive the stop signal itself.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
