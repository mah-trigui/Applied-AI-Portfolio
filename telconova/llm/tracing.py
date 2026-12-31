"""Lightweight span tracing to SQLite. Stores metadata only, never prompts."""
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_trace_id: ContextVar[str] = ContextVar("trace_id", default="")


class Tracer:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._run("CREATE TABLE IF NOT EXISTS spans(ts REAL, trace_id TEXT, kind TEXT, name TEXT,"
                  " model TEXT, latency_ms REAL, prompt_tokens INT, completion_tokens INT,"
                  " status TEXT, detail TEXT)")

    def _run(self, sql, params=()):
        con = sqlite3.connect(self.path, timeout=10)
        try:
            con.row_factory = sqlite3.Row
            with con:
                return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()

    @contextmanager
    def trace(self):
        token = _trace_id.set(uuid.uuid4().hex[:12])
        try:
            yield _trace_id.get()
        finally:
            _trace_id.reset(token)

    @contextmanager
    def span(self, kind: str, name: str, **fields):
        record = dict(model="", prompt_tokens=None, completion_tokens=None, status="ok", detail="")
        record.update(fields)
        start = time.perf_counter()
        try:
            yield record
        except Exception as exc:
            record.update(status="error", detail=type(exc).__name__)
            raise
        finally:
            self.log(kind, name, (time.perf_counter() - start) * 1000, **record)

    def log(self, kind, name, latency_ms, model="", prompt_tokens=None,
            completion_tokens=None, status="ok", detail=""):
        with self._lock:
            self._run("INSERT INTO spans VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (time.time(), _trace_id.get(), kind, name, model, latency_ms,
                       prompt_tokens, completion_tokens, status, detail[:200]))

    def spans(self, limit: int = 2000) -> list[dict]:
        return self._run("SELECT * FROM spans ORDER BY ts DESC LIMIT ?", (limit,))
