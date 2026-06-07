"""Per-session conversation history store with size cap and TTL.

Keeps an in-memory list of messages per session.  The store is useful
when a single process handles multiple concurrent agent sessions and you
want a single place to read/write conversation history.

Example::

    from agent_history_store import AgentHistoryStore

    store = AgentHistoryStore(max_messages=50)

    # Add messages to a session
    store.append("session-1", {"role": "user",      "content": "Hello!"})
    store.append("session-1", {"role": "assistant", "content": "Hi there!"})

    # Read back
    msgs = store.get("session-1")   # list of dicts
    print(len(msgs))                # 2

    # Trim to last N messages
    recent = store.last("session-1", n=1)

    # Delete session
    store.delete("session-1")
"""

from __future__ import annotations

import copy
import time
from typing import Any


class SessionNotFoundError(KeyError):
    """Raised when a session key does not exist in the store."""


class AgentHistoryStore:
    """In-memory per-session conversation history.

    Args:
        max_messages: Maximum messages per session.  When exceeded, the
                      oldest messages are dropped to keep the store under
                      the cap.  ``None`` means unlimited (default).
        ttl:          Session time-to-live in seconds.  Sessions not touched
                      within *ttl* seconds are automatically purged on the
                      next access.  ``None`` means sessions never expire
                      (default).
        clock:        Callable returning the current time as a float
                      (seconds since epoch).  Defaults to ``time.time``.
                      Useful for deterministic tests.
    """

    def __init__(
        self,
        *,
        max_messages: int | None = None,
        ttl: float | None = None,
        clock: Any = None,
    ) -> None:
        if max_messages is not None and max_messages < 1:
            raise ValueError(f"max_messages must be >= 1, got {max_messages}")
        if ttl is not None and ttl <= 0:
            raise ValueError(f"ttl must be > 0, got {ttl}")
        self._max = max_messages
        self._ttl = ttl
        self._clock = clock if clock is not None else time.time
        # session_id -> list of messages
        self._data: dict[str, list[dict[str, Any]]] = {}
        # session_id -> last-touch timestamp
        self._touched: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def append(
        self,
        session_id: str,
        message: dict[str, Any],
    ) -> AgentHistoryStore:
        """Append *message* to the history for *session_id*.

        If the session does not exist it is created automatically.
        After appending, the oldest messages are dropped if the session
        exceeds :attr:`max_messages`.

        Args:
            session_id: Unique session identifier.
            message:    Message dict (deep-copied before storing).

        Returns:
            ``self`` for chaining.
        """
        self._touch(session_id)
        self._data[session_id].append(copy.deepcopy(message))
        if self._max is not None:
            excess = len(self._data[session_id]) - self._max
            if excess > 0:
                del self._data[session_id][:excess]
        return self

    def append_all(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
    ) -> AgentHistoryStore:
        """Append multiple messages at once."""
        for m in messages:
            self.append(session_id, m)
        return self

    def replace(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
    ) -> AgentHistoryStore:
        """Replace the entire history for *session_id* with *messages*.

        Creates the session if it does not exist.
        """
        self._touch(session_id)
        self._data[session_id] = copy.deepcopy(messages)
        if self._max is not None:
            excess = len(self._data[session_id]) - self._max
            if excess > 0:
                del self._data[session_id][:excess]
        return self

    def delete(self, session_id: str) -> AgentHistoryStore:
        """Delete the session.

        Raises:
            SessionNotFoundError: If *session_id* does not exist.
        """
        self._require(session_id)
        del self._data[session_id]
        del self._touched[session_id]
        return self

    def clear(self) -> AgentHistoryStore:
        """Delete all sessions."""
        self._data.clear()
        self._touched.clear()
        return self

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get(
        self,
        session_id: str,
        *,
        default: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return a deep copy of all messages for *session_id*.

        Args:
            session_id: Session to fetch.
            default:    Value to return when the session does not exist.
                        Defaults to ``None``; pass ``[]`` if you prefer an
                        empty list.

        Returns:
            List of message dicts (deep copy).  Returns *default* if the
            session does not exist.
        """
        self._purge_expired()
        if session_id not in self._data:
            if default is not None:
                return list(default)
            return []
        self._touched[session_id] = self._clock()
        return copy.deepcopy(self._data[session_id])

    def require(self, session_id: str) -> list[dict[str, Any]]:
        """Like :meth:`get` but raises if the session does not exist."""
        self._require(session_id)
        return self.get(session_id)

    def last(self, session_id: str, *, n: int = 1) -> list[dict[str, Any]]:
        """Return the last *n* messages for *session_id*.

        If *n* is greater than the number of stored messages, every message
        is returned.  ``n=0`` returns an empty list.

        Args:
            session_id: Session to read from.
            n:          Number of trailing messages to return.  Must be a
                        non-negative integer.

        Returns:
            List of up to *n* trailing message dicts (deep copy).  Returns an
            empty list if the session does not exist.

        Raises:
            ValueError: If *n* is negative.
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        msgs = self.get(session_id)
        if n == 0:
            return []
        return msgs[-n:]

    def count(self, session_id: str) -> int:
        """Return the number of messages for *session_id* (0 if missing)."""
        self._purge_expired()
        return len(self._data.get(session_id, []))

    def has(self, session_id: str) -> bool:
        """Return ``True`` if *session_id* exists (and is not expired)."""
        self._purge_expired()
        return session_id in self._data

    def session_ids(self) -> list[str]:
        """Return sorted list of all active session IDs."""
        self._purge_expired()
        return sorted(self._data.keys())

    def session_count(self) -> int:
        """Return the number of active sessions."""
        self._purge_expired()
        return len(self._data)

    def is_empty(self) -> bool:
        """Return ``True`` if there are no active sessions."""
        return self.session_count() == 0

    # ------------------------------------------------------------------
    # TTL helpers
    # ------------------------------------------------------------------

    def touch(self, session_id: str) -> AgentHistoryStore:
        """Reset the TTL timer for *session_id* without adding a message.

        Raises:
            SessionNotFoundError: If the session does not exist.
        """
        self._require(session_id)
        self._touched[session_id] = self._clock()
        return self

    def _purge_expired(self) -> None:
        if self._ttl is None:
            return
        now = self._clock()
        expired = [
            sid for sid, ts in list(self._touched.items()) if now - ts > self._ttl
        ]
        for sid in expired:
            self._data.pop(sid, None)
            self._touched.pop(sid, None)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _touch(self, session_id: str) -> None:
        """Create session if needed and refresh its timestamp."""
        self._purge_expired()
        if session_id not in self._data:
            self._data[session_id] = []
        self._touched[session_id] = self._clock()

    def _require(self, session_id: str) -> None:
        self._purge_expired()
        if session_id not in self._data:
            raise SessionNotFoundError(session_id)

    def __repr__(self) -> str:
        return (
            f"AgentHistoryStore(sessions={self.session_count()}, "
            f"max_messages={self._max!r}, ttl={self._ttl!r})"
        )
