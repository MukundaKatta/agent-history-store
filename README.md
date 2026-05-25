# agent-history-store

Per-session conversation history store with size cap and TTL.

```python
from agent_history_store import AgentHistoryStore

store = AgentHistoryStore(max_messages=50, ttl=3600)

store.append("session-abc", {"role": "user",      "content": "Hello!"})
store.append("session-abc", {"role": "assistant", "content": "Hi there!"})

msgs = store.get("session-abc")   # deep copy, list of dicts
recent = store.last("session-abc", n=5)

store.delete("session-abc")
```

## Install

```bash
pip install agent-history-store
```

## Features

- Named per-session message lists — create on first `append`
- `max_messages` cap — oldest messages are dropped when exceeded
- `ttl` (seconds) — sessions expire after inactivity; purged lazily on next access
- Injectable `clock` for deterministic tests
- `append_all` / `replace` for batch updates
- `last(session_id, n=1)` — tail of history
- `require(session_id)` — raises `SessionNotFoundError` if missing
- `touch(session_id)` — refresh TTL without adding a message
- All reads return deep copies; store state is never mutated via returned lists
- Zero dependencies

## API

```python
s = AgentHistoryStore(*, max_messages=None, ttl=None, clock=None)

s.append(session_id, message)            -> self
s.append_all(session_id, messages)       -> self
s.replace(session_id, messages)          -> self
s.delete(session_id)                     -> self  # raises SessionNotFoundError
s.touch(session_id)                      -> self  # raises SessionNotFoundError
s.clear()                                -> self

s.get(session_id, *, default=None)       -> list[dict]
s.require(session_id)                    -> list[dict]  # raises if missing
s.last(session_id, *, n=1)              -> list[dict]
s.count(session_id)                      -> int
s.has(session_id)                        -> bool
s.session_ids()                          -> list[str]
s.session_count()                        -> int
s.is_empty()                             -> bool
```

## License

MIT
