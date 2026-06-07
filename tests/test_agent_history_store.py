"""Tests for agent_history_store.

These tests use only the standard-library :mod:`unittest` framework so they
can be run with no third-party dependencies::

    python3 -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# Allow running directly against the source tree (src/ layout) without an
# editable install, e.g. ``python3 -m unittest discover -s tests``.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent_history_store import (  # noqa: E402  (path set up above)
    AgentHistoryStore,
    SessionNotFoundError,
)

_USER = {"role": "user", "content": "Hello"}
_ASST = {"role": "assistant", "content": "Hi!"}


def make_clock(start: float = 0.0) -> list[float]:
    """Return a mutable single-element clock list.

    Increment ``ts[0]`` to advance the store's notion of time.
    """
    return [start]


class ConstructorTests(unittest.TestCase):
    def test_repr(self) -> None:
        s = AgentHistoryStore()
        r = repr(s)
        self.assertIn("sessions=0", r)
        self.assertIn("max_messages=None", r)
        self.assertIn("ttl=None", r)

    def test_invalid_max_messages(self) -> None:
        with self.assertRaises(ValueError):
            AgentHistoryStore(max_messages=0)

    def test_invalid_max_messages_negative(self) -> None:
        with self.assertRaises(ValueError):
            AgentHistoryStore(max_messages=-5)

    def test_invalid_ttl_zero(self) -> None:
        with self.assertRaises(ValueError):
            AgentHistoryStore(ttl=0)

    def test_invalid_ttl_negative(self) -> None:
        with self.assertRaises(ValueError):
            AgentHistoryStore(ttl=-1.0)

    def test_initial_empty(self) -> None:
        s = AgentHistoryStore()
        self.assertTrue(s.is_empty())
        self.assertEqual(s.session_count(), 0)
        self.assertEqual(s.session_ids(), [])


class AppendGetTests(unittest.TestCase):
    def test_append_creates_session(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        self.assertTrue(s.has("s1"))

    def test_append_returns_self(self) -> None:
        s = AgentHistoryStore()
        self.assertIs(s.append("s1", _USER), s)

    def test_get_returns_messages(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER).append("s1", _ASST)
        msgs = s.get("s1")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["role"], "assistant")

    def test_get_missing_returns_empty(self) -> None:
        s = AgentHistoryStore()
        self.assertEqual(s.get("nope"), [])

    def test_get_missing_with_default(self) -> None:
        s = AgentHistoryStore()
        result = s.get("nope", default=[{"role": "system", "content": "default"}])
        self.assertEqual(result[0]["role"], "system")

    def test_get_default_is_copied(self) -> None:
        # Mutating the returned default must not affect the caller's list.
        s = AgentHistoryStore()
        default = [{"role": "system", "content": "default"}]
        result = s.get("nope", default=default)
        result.append({"role": "user", "content": "x"})
        self.assertEqual(len(default), 1)

    def test_get_deepcopy(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        msgs = s.get("s1")
        msgs[0]["content"] = "changed"
        self.assertEqual(s.get("s1")[0]["content"], "Hello")

    def test_append_deepcopy(self) -> None:
        s = AgentHistoryStore()
        msg = {"role": "user", "content": "original"}
        s.append("s1", msg)
        msg["content"] = "mutated"
        self.assertEqual(s.get("s1")[0]["content"], "original")

    def test_append_nested_deepcopy(self) -> None:
        # Nested mutable structures must also be isolated.
        s = AgentHistoryStore()
        msg = {"role": "user", "content": "x", "meta": {"tags": ["a"]}}
        s.append("s1", msg)
        msg["meta"]["tags"].append("b")
        self.assertEqual(s.get("s1")[0]["meta"]["tags"], ["a"])


class AppendAllTests(unittest.TestCase):
    def test_append_all(self) -> None:
        s = AgentHistoryStore()
        s.append_all("s1", [_USER, _ASST])
        self.assertEqual(s.count("s1"), 2)

    def test_append_all_returns_self(self) -> None:
        s = AgentHistoryStore()
        self.assertIs(s.append_all("s1", []), s)

    def test_append_all_preserves_order(self) -> None:
        s = AgentHistoryStore()
        s.append_all(
            "s1",
            [
                {"role": "user", "content": "1"},
                {"role": "user", "content": "2"},
                {"role": "user", "content": "3"},
            ],
        )
        contents = [m["content"] for m in s.get("s1")]
        self.assertEqual(contents, ["1", "2", "3"])


class ReplaceTests(unittest.TestCase):
    def test_replace(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        s.replace("s1", [_ASST])
        msgs = s.get("s1")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "assistant")

    def test_replace_creates_session(self) -> None:
        s = AgentHistoryStore()
        s.replace("new", [_USER])
        self.assertEqual(s.count("new"), 1)

    def test_replace_returns_self(self) -> None:
        s = AgentHistoryStore()
        self.assertIs(s.replace("s1", []), s)

    def test_replace_deepcopy(self) -> None:
        s = AgentHistoryStore()
        msgs = [{"role": "user", "content": "original"}]
        s.replace("s1", msgs)
        msgs[0]["content"] = "mutated"
        self.assertEqual(s.get("s1")[0]["content"], "original")


class CountHasTests(unittest.TestCase):
    def test_count_missing(self) -> None:
        self.assertEqual(AgentHistoryStore().count("nope"), 0)

    def test_count_existing(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER).append("s1", _ASST)
        self.assertEqual(s.count("s1"), 2)

    def test_has_false(self) -> None:
        self.assertFalse(AgentHistoryStore().has("nope"))

    def test_has_true(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        self.assertTrue(s.has("s1"))


class LastTests(unittest.TestCase):
    def test_last_one(self) -> None:
        s = AgentHistoryStore()
        s.append_all("s1", [_USER, _ASST])
        self.assertEqual(s.last("s1", n=1), [_ASST])

    def test_last_default_n_is_one(self) -> None:
        s = AgentHistoryStore()
        s.append_all("s1", [_USER, _ASST])
        self.assertEqual(s.last("s1"), [_ASST])

    def test_last_all(self) -> None:
        s = AgentHistoryStore()
        s.append_all("s1", [_USER, _ASST])
        self.assertEqual(len(s.last("s1", n=5)), 2)

    def test_last_exact_length(self) -> None:
        s = AgentHistoryStore()
        s.append_all("s1", [_USER, _ASST])
        self.assertEqual(len(s.last("s1", n=2)), 2)

    def test_last_zero_returns_empty(self) -> None:
        # Regression test: n=0 must return an empty list, not everything.
        s = AgentHistoryStore()
        s.append_all("s1", [_USER, _ASST])
        self.assertEqual(s.last("s1", n=0), [])

    def test_last_negative_raises(self) -> None:
        s = AgentHistoryStore()
        s.append_all("s1", [_USER, _ASST])
        with self.assertRaises(ValueError):
            s.last("s1", n=-1)

    def test_last_missing(self) -> None:
        self.assertEqual(AgentHistoryStore().last("nope"), [])

    def test_last_returns_deepcopy(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        tail = s.last("s1", n=1)
        tail[0]["content"] = "changed"
        self.assertEqual(s.get("s1")[0]["content"], "Hello")


class RequireTests(unittest.TestCase):
    def test_require_ok(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        self.assertEqual(len(s.require("s1")), 1)

    def test_require_missing_raises(self) -> None:
        with self.assertRaises(SessionNotFoundError):
            AgentHistoryStore().require("nope")

    def test_session_not_found_is_keyerror(self) -> None:
        # SessionNotFoundError subclasses KeyError for ``except KeyError`` use.
        self.assertTrue(issubclass(SessionNotFoundError, KeyError))


class DeleteClearTests(unittest.TestCase):
    def test_delete(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        s.delete("s1")
        self.assertFalse(s.has("s1"))

    def test_delete_missing_raises(self) -> None:
        with self.assertRaises(SessionNotFoundError):
            AgentHistoryStore().delete("nope")

    def test_delete_returns_self(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER)
        self.assertIs(s.delete("s1"), s)

    def test_delete_removes_touch_entry(self) -> None:
        # Deleting must not leave a dangling TTL timestamp behind.
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        s.delete("s1")
        # Re-create and ensure it is fresh, not immediately expired.
        ts[0] = 100.0
        s.append("s1", _ASST)
        self.assertTrue(s.has("s1"))

    def test_clear(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER).append("s2", _ASST)
        s.clear()
        self.assertTrue(s.is_empty())

    def test_clear_returns_self(self) -> None:
        s = AgentHistoryStore()
        self.assertIs(s.clear(), s)


class SessionListingTests(unittest.TestCase):
    def test_session_ids_sorted(self) -> None:
        s = AgentHistoryStore()
        s.append("z", _USER).append("a", _USER).append("m", _USER)
        self.assertEqual(s.session_ids(), ["a", "m", "z"])

    def test_session_count(self) -> None:
        s = AgentHistoryStore()
        s.append("s1", _USER).append("s2", _ASST)
        self.assertEqual(s.session_count(), 2)


class MaxMessagesTests(unittest.TestCase):
    def test_max_messages_cap(self) -> None:
        s = AgentHistoryStore(max_messages=2)
        s.append("s1", {"role": "user", "content": "1"})
        s.append("s1", {"role": "user", "content": "2"})
        s.append("s1", {"role": "user", "content": "3"})
        msgs = s.get("s1")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["content"], "2")
        self.assertEqual(msgs[1]["content"], "3")

    def test_max_messages_replace(self) -> None:
        s = AgentHistoryStore(max_messages=2)
        s.replace(
            "s1",
            [
                {"role": "user", "content": "a"},
                {"role": "user", "content": "b"},
                {"role": "user", "content": "c"},
            ],
        )
        self.assertEqual(s.count("s1"), 2)
        self.assertEqual(s.get("s1")[0]["content"], "b")

    def test_max_messages_one(self) -> None:
        s = AgentHistoryStore(max_messages=1)
        s.append_all("s1", [_USER, _ASST])
        msgs = s.get("s1")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "assistant")


class TTLTests(unittest.TestCase):
    def test_ttl_session_expires(self) -> None:
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        ts[0] = 11.0  # advance past TTL
        self.assertFalse(s.has("s1"))

    def test_ttl_session_not_expired(self) -> None:
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        ts[0] = 9.0  # within TTL
        self.assertTrue(s.has("s1"))

    def test_ttl_boundary_not_expired(self) -> None:
        # At exactly ttl seconds the session is still alive (purge uses >).
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        ts[0] = 10.0
        self.assertTrue(s.has("s1"))

    def test_ttl_get_refreshes_timer(self) -> None:
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        ts[0] = 9.0
        s.get("s1")  # access refreshes the timer
        ts[0] = 18.0
        self.assertTrue(s.has("s1"))

    def test_ttl_touch_resets_timer(self) -> None:
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        ts[0] = 9.0
        s.touch("s1")  # refresh at t=9
        ts[0] = 18.0  # 9 seconds after touch — still within TTL
        self.assertTrue(s.has("s1"))
        ts[0] = 20.0  # 11 seconds after touch — expired
        self.assertFalse(s.has("s1"))

    def test_touch_returns_self(self) -> None:
        s = AgentHistoryStore(ttl=10.0, clock=lambda: 0.0)
        s.append("s1", _USER)
        self.assertIs(s.touch("s1"), s)

    def test_touch_missing_raises(self) -> None:
        s = AgentHistoryStore(ttl=10.0, clock=lambda: 0.0)
        with self.assertRaises(SessionNotFoundError):
            s.touch("nope")

    def test_ttl_purges_from_session_ids(self) -> None:
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=5.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        s.append("s2", _USER)
        ts[0] = 6.0
        self.assertEqual(s.session_ids(), [])

    def test_ttl_expired_count_is_zero(self) -> None:
        ts = make_clock(0.0)
        s = AgentHistoryStore(ttl=5.0, clock=lambda: ts[0])
        s.append("s1", _USER)
        ts[0] = 6.0
        self.assertEqual(s.count("s1"), 0)
        self.assertEqual(s.session_count(), 0)


if __name__ == "__main__":
    unittest.main()
