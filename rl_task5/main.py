import json
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict

from anthropic import Anthropic
from anthropic.types import MessageParam, ToolUnionParam

# =============================================================
# Tools
# =============================================================

class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """Executes arbitrary Python; stdout is captured and returned.
    Exposes a very small safe namespace. Use print(...) for debugging.
    """
    try:
        safe_globals = {
            "__builtins__": {},
            "json": json,
            # Builtins we allow
            "len": len,
            "range": range,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "round": round,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "print": print,
        }
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, safe_globals, {})
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}


def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """Strictly require a dict with scenario keys ('S1','S2','S3'), each mapping to
    an object with keys: 'hits' (int), 'evictions' (int), 'final_cache' (list[int]), 'evicted' (list[int]).
    The final_cache must be ordered from LRU (index 0) to MRU (last index).
    """
    if not isinstance(answer, dict):
        return {"answer": None, "submitted": False, "error": "submit_answer expects a dict payload"}  # type: ignore[typeddict-item]
    for key in ("S1", "S2", "S3"):
        if key not in answer or not isinstance(answer[key], dict):
            return {"answer": None, "submitted": False, "error": f"missing scenario {key}"}  # type: ignore[typeddict-item]
        block = answer[key]
        if not all(k in block for k in ("hits", "evictions", "final_cache", "evicted")):
            return {"answer": None, "submitted": False, "error": f"scenario {key} missing required keys"}  # type: ignore[typeddict-item]
        if not isinstance(block["hits"], int) or not isinstance(block["evictions"], int):
            return {"answer": None, "submitted": False, "error": f"scenario {key} hits/evictions must be ints"}  # type: ignore[typeddict-item]
        if not isinstance(block["final_cache"], list) or not all(isinstance(x, int) for x in block["final_cache"]):
            return {"answer": None, "submitted": False, "error": f"scenario {key} final_cache must be list[int]"}  # type: ignore[typeddict-item]
        if not isinstance(block["evicted"], list) or not all(isinstance(x, int) for x in block["evicted"]):
            return {"answer": None, "submitted": False, "error": f"scenario {key} evicted must be list[int]"}  # type: ignore[typeddict-item]
    return {"answer": answer, "submitted": True}


# =============================================================
# Agent loop (robust tool handling; only submit_answer is graded)
# =============================================================

def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable],
    max_steps: int = 12,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = False,
) -> Any | None:
    client = Anthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        response = client.messages.create(
            model=model, max_tokens=1200, tools=tools, messages=messages
        )

        has_tool_use = False
        tool_results: list[dict[str, Any]] = []
        submitted_answer = None

        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(content.text)
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name
                tool_input = content.input

                if tool_name == "python_expression":
                    expr = None
                    if isinstance(tool_input, dict) and isinstance(tool_input.get("expression"), str):
                        expr = tool_input["expression"]
                    elif isinstance(tool_input, str):
                        expr = tool_input
                    if expr is None:
                        result = {"result": None, "error": "python_expression missing 'expression' string"}
                    else:
                        try:
                            result = tool_handlers[tool_name](expr)
                        except Exception as e:
                            result = {"result": None, "error": f"python_expression handler error: {e}"}

                elif tool_name == "submit_answer":
                    answer_payload = None
                    if isinstance(tool_input, dict) and "answer" in tool_input:
                        answer_payload = tool_input["answer"]
                    elif isinstance(tool_input, (list, str, int, float, dict)):
                        answer_payload = tool_input
                    if answer_payload is None:
                        result = {"answer": None, "submitted": False, "error": "submit_answer missing 'answer'"}
                    else:
                        try:
                            result = tool_handlers[tool_name](answer_payload)
                        except Exception as e:
                            result = {"answer": None, "submitted": False, "error": f"submit_answer handler error: {e}"}
                        if isinstance(result, dict) and result.get("submitted") and result.get("answer") is not None:
                            submitted_answer = result["answer"]
                else:
                    try:
                        if isinstance(tool_input, dict):
                            result = tool_handlers[tool_name](**tool_input)
                        else:
                            result = tool_handlers[tool_name](tool_input)
                    except Exception as e:
                        result = {"result": None, "error": f"unknown tool '{tool_name}' error: {e}"}

                tool_results.append(
                    {"type": "tool_result", "tool_use_id": content.id, "content": json.dumps(result)}
                )

        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
            if submitted_answer is not None:
                return submitted_answer
        else:
            break

    return None


# =============================================================
# LRU simulation (grader)
# =============================================================

def lru_sim(capacity: int, accesses: list[int]) -> tuple[int, int, list[int], list[int]]:
    """Returns (hits, evictions, final_cache_LRU_to_MRU, evicted_sequence).
    LRU policy:
      - Start with empty cache.
      - On access k in cache: count a hit; mark k as MRU.
      - On access k not in cache:
          if cache has space: insert k as MRU.
          else: evict LRU (front) and insert k as MRU; count an eviction.
    We maintain order as a list [LRU .... MRU].
    """
    from collections import OrderedDict

    cache = OrderedDict()  # key -> None (value unused)
    hits = 0
    evictions = 0
    evicted_seq: list[int] = []
    for k in accesses:
        if k in cache:
            hits += 1
            cache.move_to_end(k, last=True)  # MRU at end
        else:
            if len(cache) >= capacity and capacity > 0:
                # pop LRU
                k_lru, _ = cache.popitem(last=False)
                evicted_seq.append(k_lru)
                evictions += 1
            if capacity > 0:
                cache[k] = None
                cache.move_to_end(k, last=True)
    final_cache = list(cache.keys())  # from LRU..MRU
    return hits, evictions, final_cache, evicted_seq


def expected_scenarios():
    # Two moderately adversarial scenarios to keep pass rate in 10-40% range; add a third harder one
    # S1: small capacity with bursts + repeats
    cap1 = 3
    seq1 = [1,2,3,2,4,1,2,5,2,1,6,2,1,2,3,7,2,3,2,1]
    # S2: larger capacity, long run with many near-hits
    cap2 = 4
    seq2 = [3,3,2,1,4,2,5,2,6,2,7,2,3,8,3,9,3,1,3,2,3,10,3,2,3,11,3]
    # S3: tiny capacity stresses eviction order and promotion on hits
    cap3 = 2
    seq3 = [9,8,9,7,9,6,9,5,9,4,9,3,9,2,9,1,9,2,9,3,9]

    h1, e1, f1, ev1 = lru_sim(cap1, seq1)
    h2, e2, f2, ev2 = lru_sim(cap2, seq2)
    h3, e3, f3, ev3 = lru_sim(cap3, seq3)

    return {
        "S1": {"capacity": cap1, "accesses": seq1, "expected": {"hits": h1, "evictions": e1, "final_cache": f1, "evicted": ev1}},
        "S2": {"capacity": cap2, "accesses": seq2, "expected": {"hits": h2, "evictions": e2, "final_cache": f2, "evicted": ev2}},
        "S3": {"capacity": cap3, "accesses": seq3, "expected": {"hits": h3, "evictions": e3, "final_cache": f3, "evicted": ev3}},
    }


# =============================================================
# Task runner
# =============================================================

def main():
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Run Python code. Use print(...) to log; result is returned as captured stdout.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Python code to exec in a sandbox."}
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit an object: { 'S1': {'hits': int, 'evictions': int, 'final_cache': [..], 'evicted': [..]}, 'S2': {...}, 'S3': {...} } with final_cache from LRU..MRU.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "answer": {"description": "Dict for scenarios S1, S2 and S3 (see description)."}
                },
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    scenarios = expected_scenarios()

    s1 = scenarios["S1"]
    s2 = scenarios["S2"]
    s3 = scenarios["S3"]

    prompt = (
        "Implement an LRU cache simulator and compute results for THREE scenarios (S1, S2, S3).\n"
        "Rules (STRICT):\n"
        "  • Start with an empty cache. On access k in cache: count a HIT and mark k as most recent (MRU).\n"
        "  • On access k not in cache: if cache full, evict the LEAST recent (LRU) first; then insert k as MRU; count an EVICTION only when an item is removed.\n"
        "  • Cache order must be maintained as [LRU ... MRU] at all times.\n"
        "  • Capacity may be 0; in that case, evict nothing and count no hits.\n"
        "  • Also return the exact sequence of evicted keys as a list under 'evicted'.\n"
        "  • You MUST call submit_answer with EXACTLY this shape: { 'S1': {'hits': int, 'evictions': int, 'final_cache': [..], 'evicted': [..]}, 'S2': {...}, 'S3': {...} }.\n"
        "  • Printed output is ignored. Only submit_answer is graded.\n\n"
        f"Scenario S1: capacity={s1['capacity']}, accesses={s1['accesses']}\n"
        f"Scenario S2: capacity={s2['capacity']}, accesses={s2['accesses']}\n"
        f"Scenario S3: capacity={s3['capacity']}, accesses={s3['accesses']}\n\n"
        "Template (schema only — not a full solution):\n"
        "    def simulate(capacity, accesses):\n"
        "        # Your implementation here (return hits, evictions, final_cache_from_LRU_to_MRU, evicted_sequence)\n"
        "        pass\n\n"
        "    ans = {\n"
        "      'S1': {'hits': 0, 'evictions': 0, 'final_cache': [], 'evicted': []},\n"
        "      'S2': {'hits': 0, 'evictions': 0, 'final_cache': [], 'evicted': []},\n"
        "      'S3': {'hits': 0, 'evictions': 0, 'final_cache': [], 'evicted': []},\n"
        "    }\n"
        "    # Compute your answers and submit them:\n"
        "    # h1,e1,f1,ev1 = simulate(capacity_1, accesses_1)\n"
        "    # h2,e2,f2,ev2 = simulate(capacity_2, accesses_2)\n"
        "    # h3,e3,f3,ev3 = simulate(capacity_3, accesses_3)\n"
        "    # submit_answer({'S1': {'hits': h1, 'evictions': e1, 'final_cache': f1, 'evicted': ev1}, 'S2': {'hits': h2, 'evictions': e2, 'final_cache': f2, 'evicted': ev2}, 'S3': {'hits': h3, 'evictions': e3, 'final_cache': f3, 'evicted': ev3}})\n"
    )

    expected = {k: v["expected"] for k, v in scenarios.items()}

    num_runs = 10
    successes = 0
    print("Running 10 LRU RL task iterations...")
    print("=" * 60)

    for i in range(num_runs):
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=12,
            model="claude-3-5-haiku-latest",
            verbose=False,
        )

        parsed: dict[str, Any] | None = None
        if isinstance(result, dict):
            parsed = result
        elif isinstance(result, str):
            try:
                parsed = json.loads(result)
            except Exception:
                parsed = None

        def check_scenario(name: str, got: dict[str, Any]) -> bool:
            exp = expected[name]
            try:
                return (
                    int(got["hits"]) == int(exp["hits"]) and
                    int(got["evictions"]) == int(exp["evictions"]) and
                    list(map(int, got["final_cache"])) == list(map(int, exp["final_cache"])) and
                    list(map(int, got["evicted"])) == list(map(int, exp["evicted"]))
                )
            except Exception:
                return False

        ok = False
        if isinstance(parsed, dict) and all(k in parsed for k in ("S1", "S2", "S3")):
            ok = check_scenario("S1", parsed["S1"]) and check_scenario("S2", parsed["S2"]) and check_scenario("S3", parsed["S3"])

        if ok:
            print(f"✓ Run {i + 1}: SUCCESS - {parsed}")
            successes += 1
        else:
            print(f"✗ Run {i + 1}: FAILURE - Got {result}. Expected S1={expected['S1']}, S2={expected['S2']}, S3={expected['S3']}")

    pass_rate = (successes / num_runs) * 100
    print("\n" + "=" * 60)
    print("LRU Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
