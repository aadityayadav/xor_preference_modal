# RL Task Harness

This submission contains five reinforcement-learning evaluation scripts. The first two tasks are math based, while the final three target algorithmic coding.

## Task Summaries
- `rl_task1` (math): median derivative estimation from fourth-order central differences with strict tool-calling and rounding rules.
- `rl_task2` (math): rank-and-select the second-lowest value of `sin(5x) + 0.2*x**2` over a fixed candidate set via tool-based evaluation.
- `rl_task3` (coding): simulate a token-bucket rate limiter that combines time-varying refill, sliding windows, refractory periods, and global quotas.
- `rl_task4` (coding): implement heap-based Dijkstra with lexicographic tie-breaking and emit distances/predecessors in a precise JSON schema.
- `rl_task5` (coding): build an LRU cache simulator that tracks hits, evictions, final cache state, and eviction order across three scenarios.

## Running the Tasks
Use `uv run` so dependencies from `pyproject.toml` are available. Each task exposes a standalone driver:

```bash
uv run python rl_task1/main.py
uv run python rl_task2/main.py
uv run python rl_task3/main.py
uv run python rl_task4/main.py
uv run python rl_task5/main.py
```

