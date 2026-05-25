"""Tests for agent_history_store."""

from __future__ import annotations

import pytest

from agent_history_store import AgentHistoryStore, SessionNotFoundError

_USER = {"role": "user", "content": "Hello"}
_ASST = {"role": "assistant", "content": "Hi!"}


# ---------------------------------------------------------------------------
# Constructor / repr
# ---------------------------------------------------------------------------


def test_repr():
    s = AgentHistoryStore()
    assert "sessions=0" in repr(s)
    assert "max_messages=None" in repr(s)
    assert "ttl=None" in repr(s)


def test_invalid_max_messages():
    with pytest.raises(ValueError):
        AgentHistoryStore(max_messages=0)


def test_invalid_ttl():
    with pytest.raises(ValueError):
        AgentHistoryStore(ttl=0)


def test_initial_empty():
    s = AgentHistoryStore()
    assert s.is_empty() is True
    assert s.session_count() == 0
    assert s.session_ids() == []


# ---------------------------------------------------------------------------
# append / get
# ---------------------------------------------------------------------------


def test_append_creates_session():
    s = AgentHistoryStore()
    s.append("s1", _USER)
    assert s.has("s1") is True


def test_append_returns_self():
    s = AgentHistoryStore()
    assert s.append("s1", _USER) is s


def test_get_returns_messages():
    s = AgentHistoryStore()
    s.append("s1", _USER).append("s1", _ASST)
    msgs = s.get("s1")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"


def test_get_missing_returns_empty():
    s = AgentHistoryStore()
    assert s.get("nope") == []


def test_get_missing_with_default():
    s = AgentHistoryStore()
    result = s.get("nope", default=[{"role": "system", "content": "default"}])
    assert result[0]["role"] == "system"


def test_get_deepcopy():
    s = AgentHistoryStore()
    s.append("s1", _USER)
    msgs = s.get("s1")
    msgs[0]["content"] = "changed"
    assert s.get("s1")[0]["content"] == "Hello"


def test_append_deepcopy():
    s = AgentHistoryStore()
    msg = {"role": "user", "content": "original"}
    s.append("s1", msg)
    msg["content"] = "mutated"
    assert s.get("s1")[0]["content"] == "original"


# ---------------------------------------------------------------------------
# append_all
# ---------------------------------------------------------------------------


def test_append_all():
    s = AgentHistoryStore()
    s.append_all("s1", [_USER, _ASST])
    assert s.count("s1") == 2


def test_append_all_returns_self():
    s = AgentHistoryStore()
    assert s.append_all("s1", []) is s


# ---------------------------------------------------------------------------
# replace
# ---------------------------------------------------------------------------


def test_replace():
    s = AgentHistoryStore()
    s.append("s1", _USER)
    s.replace("s1", [_ASST])
    msgs = s.get("s1")
    assert len(msgs) == 1
    assert msgs[0]["role"] == "assistant"


def test_replace_creates_session():
    s = AgentHistoryStore()
    s.replace("new", [_USER])
    assert s.count("new") == 1


def test_replace_returns_self():
    s = AgentHistoryStore()
    assert s.replace("s1", []) is s


# ---------------------------------------------------------------------------
# count / has
# ---------------------------------------------------------------------------


def test_count_missing():
    assert AgentHistoryStore().count("nope") == 0


def test_count_existing():
    s = AgentHistoryStore()
    s.append("s1", _USER).append("s1", _ASST)
    assert s.count("s1") == 2


def test_has_false():
    assert AgentHistoryStore().has("nope") is False


def test_has_true():
    s = AgentHistoryStore()
    s.append("s1", _USER)
    assert s.has("s1") is True


# ---------------------------------------------------------------------------
# last
# ---------------------------------------------------------------------------


def test_last_one():
    s = AgentHistoryStore()
    s.append_all("s1", [_USER, _ASST])
    assert s.last("s1", n=1) == [_ASST]


def test_last_all():
    s = AgentHistoryStore()
    s.append_all("s1", [_USER, _ASST])
    assert len(s.last("s1", n=5)) == 2


def test_last_missing():
    assert AgentHistoryStore().last("nope") == []


# ---------------------------------------------------------------------------
# require
# ---------------------------------------------------------------------------


def test_require_ok():
    s = AgentHistoryStore()
    s.append("s1", _USER)
    assert len(s.require("s1")) == 1


def test_require_missing_raises():
    with pytest.raises(SessionNotFoundError):
        AgentHistoryStore().require("nope")


# ---------------------------------------------------------------------------
# delete / clear
# ---------------------------------------------------------------------------


def test_delete():
    s = AgentHistoryStore()
    s.append("s1", _USER)
    s.delete("s1")
    assert s.has("s1") is False


def test_delete_missing_raises():
    with pytest.raises(SessionNotFoundError):
        AgentHistoryStore().delete("nope")


def test_delete_returns_self():
    s = AgentHistoryStore()
    s.append("s1", _USER)
    assert s.delete("s1") is s


def test_clear():
    s = AgentHistoryStore()
    s.append("s1", _USER).append("s2", _ASST)
    s.clear()
    assert s.is_empty()


def test_clear_returns_self():
    s = AgentHistoryStore()
    assert s.clear() is s


# ---------------------------------------------------------------------------
# session_ids / session_count
# ---------------------------------------------------------------------------


def test_session_ids_sorted():
    s = AgentHistoryStore()
    s.append("z", _USER).append("a", _USER).append("m", _USER)
    assert s.session_ids() == ["a", "m", "z"]


def test_session_count():
    s = AgentHistoryStore()
    s.append("s1", _USER).append("s2", _ASST)
    assert s.session_count() == 2


# ---------------------------------------------------------------------------
# max_messages
# ---------------------------------------------------------------------------


def test_max_messages_cap():
    s = AgentHistoryStore(max_messages=2)
    s.append("s1", {"role": "user", "content": "1"})
    s.append("s1", {"role": "user", "content": "2"})
    s.append("s1", {"role": "user", "content": "3"})
    msgs = s.get("s1")
    assert len(msgs) == 2
    assert msgs[0]["content"] == "2"
    assert msgs[1]["content"] == "3"


def test_max_messages_replace():
    s = AgentHistoryStore(max_messages=2)
    s.replace(
        "s1",
        [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
        ],
    )
    assert s.count("s1") == 2
    assert s.get("s1")[0]["content"] == "b"


# ---------------------------------------------------------------------------
# TTL
# ---------------------------------------------------------------------------


def make_clock(start: float = 0.0) -> list:
    """Return a mutable clock list; increment ts[0] to advance time."""
    return [start]


def test_ttl_session_expires():
    ts = make_clock(0.0)
    s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
    s.append("s1", _USER)
    ts[0] = 11.0  # advance past TTL
    assert s.has("s1") is False


def test_ttl_session_not_expired():
    ts = make_clock(0.0)
    s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
    s.append("s1", _USER)
    ts[0] = 9.0  # within TTL
    assert s.has("s1") is True


def test_ttl_touch_resets_timer():
    ts = make_clock(0.0)
    s = AgentHistoryStore(ttl=10.0, clock=lambda: ts[0])
    s.append("s1", _USER)
    ts[0] = 9.0
    s.touch("s1")  # refresh at t=9
    ts[0] = 18.0  # 9 seconds after touch — still within TTL
    assert s.has("s1") is True
    ts[0] = 20.0  # 11 seconds after touch — expired
    assert s.has("s1") is False


def test_touch_missing_raises():
    s = AgentHistoryStore(ttl=10.0, clock=lambda: 0.0)
    with pytest.raises(SessionNotFoundError):
        s.touch("nope")


def test_ttl_purges_from_session_ids():
    ts = make_clock(0.0)
    s = AgentHistoryStore(ttl=5.0, clock=lambda: ts[0])
    s.append("s1", _USER)
    s.append("s2", _USER)
    ts[0] = 6.0
    assert s.session_ids() == []
