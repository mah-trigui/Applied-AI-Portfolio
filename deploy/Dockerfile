# Containerized TelcoNova support chatbot
# Build from the REPO ROOT (context = whole repo, the app imports shared/ and rag_assistant/):
#   docker build -f deploy/Dockerfile -t telconova-chat .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Minimal deps for the chatbot API (RAG + FastAPI only)
COPY deploy/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# App code (paths must match the repo layout)
COPY shared/*.py shared/
COPY rag_assistant/src/*.py rag_assistant/src/
COPY chatbot/server.py chatbot/__init__.py chatbot/
COPY chatbot/src/*.py chatbot/src/

RUN useradd -m appuser && chown -R appuser /app
USER appuser
RUN python -m rag_assistant.src.make_facts && \
    python -m rag_assistant.src.make_corpus && \
    python -c "from rag_assistant.src.index import build; assert build('sections') > 0"

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health')"

# GEN_MODEL / GROQ_API_KEY etc. must be provided by the platform (env/secret),
# never baked into the image.
CMD ["uvicorn", "chatbot.server:app", "--host", "0.0.0.0", "--port", "8080"]
