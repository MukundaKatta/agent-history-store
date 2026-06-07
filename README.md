# agent-history-store

Per-session conversation history store with size cap and TTL.

`agent-history-store` is a tiny, dependency-free, in-memory store for keeping
conversation history when a single process juggles many concurrent agent /
chat sessions. Each session is a list of message dicts (the
`{"role": ..., "content": ...}` shape used by most LLM chat APIs). The store
adds two common concerns on top of a plain dict:

- **Size cap** (`max_messages`) so a runaway session can't grow without bound.
- **Time-to-live** (`ttl`) so idle sessions are purged automatically.

All reads return deep copies, so callers can never accidentally mutate stored
state through a returned list.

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
s.last(session_id, *, n=1)               -> list[dict]  # n must be >= 0
s.count(session_id)                      -> int
s.has(session_id)                        -> bool
s.session_ids()                          -> list[str]
s.session_count()                        -> int
s.is_empty()                             -> bool
```

### Notes on behaviour

- `get` / `last` / `require` all return **deep copies**; mutating the result
  never affects stored state.
- `last(session_id, n=0)` returns `[]`; a negative `n` raises `ValueError`.
- Reading a session (via `get`, `last`, `require`, or `touch`) refreshes its
  TTL timer. `count`, `has`, `session_ids`, and `session_count` purge expired
  sessions lazily but do **not** refresh timers.
- `delete`, `touch`, and `require` raise `SessionNotFoundError` (a subclass of
  `KeyError`) when the session is missing.
- Constructing with `max_messages < 1` or `ttl <= 0` raises `ValueError`.

## Development

The test suite uses only the standard-library `unittest` module — no
third-party dependencies are required to run it:

```bash
python3 -m unittest discover -s tests -v
```

Linting / formatting (optional, requires the `dev` extra):

```bash
pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
```

## License

MIT
