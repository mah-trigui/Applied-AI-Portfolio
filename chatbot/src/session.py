"""TelcoNova sample-data code for chatbot (session).

In-memory conversation sessions.

POC limitation (stated on purpose): sessions live in process memory only —
no persistence, single worker. A production bot would use Redis/Postgres.

No real subscriber or network records are used."""
# Portfolio code: chatbot/src/session.py
import itertools
import threading

_turn = itertools.count(1)
_LOCK = threading.Lock()


class Session:
    def __init__(self, sid: str, max_turns: int = 6):
        self.sid = sid
        self.max_turns = max_turns
        self.turns: list[dict] = []  # {n, role, content}

    def add(self, role: str, content: str) -> dict:
        with _LOCK:
            msg = {"n": next(_turn), "role": role, "content": content}
        self.turns.append(msg)
        return msg

    def history(self):
        """Last max_turns exchanges (user+assistant messages), oldest first."""
        return self.turns[-2 * self.max_turns:]

    def as_chat_messages(self):
        return [{"role": m["role"], "content": m["content"]} for m in self.history()]


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get(self, sid: str) -> Session:
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = Session(sid)
            return self._sessions[sid]

    def reset(self, sid: str):
        with self._lock:
            self._sessions.pop(sid, None)

    def __len__(self):
        return len(self._sessions)


STORE = SessionStore()
