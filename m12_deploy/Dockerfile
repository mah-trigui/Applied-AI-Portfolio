# M12 — containerized TelcoNova support chatbot
# Build from the REPO ROOT (context = whole repo, the app imports shared/ and p1_rag/):
#   docker build -f m12_deploy/Dockerfile -t telconova-chat .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Minimal deps for the chatbot API (RAG + FastAPI only)
COPY m12_deploy/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# App code (paths must match the repo layout)
COPY shared/*.py shared/
COPY p1_rag_assistant/src/*.py p1_rag_assistant/src/
COPY m10_chatbot/server.py m10_chatbot/__init__.py m10_chatbot/
COPY m10_chatbot/src/*.py m10_chatbot/src/

RUN useradd -m appuser && chown -R appuser /app
USER appuser
RUN python -m p1_rag_assistant.src.make_facts && \
    python -m p1_rag_assistant.src.make_corpus && \
    python -c "from p1_rag_assistant.src.index import build; assert build('sections') > 0"

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health')"

# GEN_MODEL / GROQ_API_KEY etc. must be provided by the platform (env/secret),
# never baked into the image.
CMD ["uvicorn", "m10_chatbot.server:app", "--host", "0.0.0.0", "--port", "8080"]
