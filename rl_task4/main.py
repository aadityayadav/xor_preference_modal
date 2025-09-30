import json
import math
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
    """Tool that evaluates Python expressions using exec. Use print(...) to emit output; stdout is captured and returned."""
    try:
        safe_globals = {
            "__builtins__": {},
            "math": math,
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "len": len,
            "range": range,
            "round": round,
            "int": int,
            "float": float,
            "str": str,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "set": set,
            "print": print,
            "json": json,
            "heapq": __import__("heapq"),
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
    """Strictly require a dict with graph keys mapping to objects that contain 'dist' and 'prev'."""
    if not isinstance(answer, dict):
        return {"answer": None, "submitted": False, "error": "submit_answer expects a dict payload"}  # type: ignore[typeddict-item]
    for k, v in answer.items():
        if not isinstance(v, dict) or "dist" not in v or "prev" not in v:
            return {"answer": None, "submitted": False, "error": "Each graph entry must have 'dist' and 'prev'"}  # type: ignore[typeddict-item]
    return {"answer": answer, "submitted": True}


# =============================================================
# Agent loop (robust tool input handling; submit_answer only is graded)
# =============================================================

def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable],
    max_steps: int = 8,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools, returning ONLY the value passed to submit_answer (or None if not submitted).
    """
    client = Anthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = client.messages.create(
            model=model, max_tokens=1200, tools=tools, messages=messages
        )

        has_tool_use = False
        tool_results = []
        submitted_answer = None

        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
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
                        if verbose:
                            print("\npython_expression: invalid input (expected dict with 'expression' or raw string)")
                    else:
                        if verbose:
                            print("\nInput:\n```")
                            for line in expr.split("\n"):
                                print(line)
                            print("```")
                        try:
                            result = tool_handlers[tool_name](expr)
                        except Exception as e:
                            result = {"result": None, "error": f"python_expression handler error: {e}"}
                        if verbose:
                            print("\nOutput:\n```")
                            print(result)
                            print("```")

                elif tool_name == "submit_answer":
                    answer_payload = None
                    if isinstance(tool_input, dict) and "answer" in tool_input:
                        answer_payload = tool_input["answer"]
                    elif isinstance(tool_input, (list, str, int, float, dict)):
                        answer_payload = tool_input
                    if answer_payload is None:
                        result = {"answer": None, "submitted": False, "error": "submit_answer missing 'answer'"}
                        if verbose:
                            print("\nsubmit_answer: invalid input (expected dict with 'answer' or raw payload)")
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
                    {
                        "type": "tool_result",
                        "tool_use_id": content.id,
                        "content": json.dumps(result),
                    }
                )

        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer.")
                return submitted_answer
        else:
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


# =============================================================
# Reference Dijkstra (for grading)
# =============================================================

import heapq

def dijkstra_ref(nodes: list[str], graph: dict[str, list[tuple[str, int]]], src: str):
    INF = float('inf')
    dist = {u: (0 if u == src else INF) for u in nodes}
    prev: dict[str, str | None] = {u: None for u in nodes}
    h: list[tuple[int, str]] = [(0, src)]
    seen = set()
    while h:
        d,u = heapq.heappop(h)
        if d != dist[u]:
            continue
        if u in seen:
            continue
        seen.add(u)
        for v,w in graph.get(u, []):
            if w < 0:
                raise ValueError("Negative weight not allowed")
            nd = d + w
            cur = dist[v]
            # Relax with tie-break: prefer lexicographically smaller predecessor on equal distance
            if nd < cur or (nd == cur and (prev[v] is None or u < prev[v])):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(h, (nd, v))
    return dist, prev


# =============================================================
# Hidden test graphs (moderately adversarial)
# =============================================================

def test_graphs():
    # G1: equal-length alternatives A->D via B or C; zero-weight edges; unreachable Z
    nodes1 = list("ABCDEFZ")
    g1 = {
        'A': [('B',1), ('C',2)],
        'B': [('D',2), ('C',0)],
        'C': [('D',1)],
        'D': [('E',0)],
        'E': [('F',3)],
    }
    src1 = 'A'

    # G2: multiple ties and zero-weight diamonds, plus leaf H and isolated X
    nodes2 = list("ABCDEFGHX")
    g2 = {
        'A': [('B',1), ('C',1)],
        'B': [('D',1), ('E',2)],
        'C': [('D',1), ('E',2)],
        'D': [('F',0)],
        'E': [('F',0)],
        'F': [('G',1)],
        'G': [('H',0)],
    }
    src2 = 'A'

    return {
        'G1': (nodes1, g1, src1),
        'G2': (nodes2, g2, src2),
    }


def expected_answers():
    exp = {}
    for name, (nodes, g, src) in test_graphs().items():
        dist, prev = dijkstra_ref(nodes, g, src)
        # JSON-friendly: use 'inf' string for unreachable
        dist_json = {k: ("inf" if math.isinf(v) else int(v)) for k, v in dist.items()}
        prev_json = {k: (v if v is not None else None) for k, v in prev.items()}
        exp[name] = {"dist": dist_json, "prev": prev_json}
    return exp


def validate_submission(parsed: dict[str, Any]) -> bool:
    """Distances must match ground truth exactly; predecessors must be consistent with those distances."""
    graphs = test_graphs()
    expected = expected_answers()

    for name, (nodes, g, src) in graphs.items():
        if name not in parsed or not isinstance(parsed[name], dict):
            return False
        block = parsed[name]
        if "dist" not in block or "prev" not in block:
            return False
        dist_sub = block["dist"]
        prev_sub = block["prev"]
        if not isinstance(dist_sub, dict) or not isinstance(prev_sub, dict):
            return False

        # 1) Distances must match expected exactly (ints or "inf")
        dist_exp = expected[name]["dist"]
        for u in nodes:
            if u not in dist_sub:
                return False
            v_sub = dist_sub[u]
            v_exp = dist_exp[u]
            if v_exp == "inf":
                if v_sub != "inf":
                    return False
            else:
                try:
                    if int(v_sub) != int(v_exp):
                        return False
                except Exception:
                    return False

        # 2) Predecessors must be present for all nodes and consistent with distances
        for u in nodes:
            if u not in prev_sub:
                return False
            p = prev_sub[u]

            # source rules
            if u == src:
                if p is not None:
                    return False
                if dist_sub[u] == "inf" or int(dist_sub[u]) != 0:
                    return False
                continue

            # unreachable rules
            if dist_sub[u] == "inf":
                if p is not None:
                    return False
                continue

            # reachable non-source: predecessor must define a valid shortest-step
            if p is None or p not in nodes:
                return False

            # find edge p->u
            w = None
            for vv, ww in g.get(p, []):
                if vv == u:
                    w = ww
                    break
            if w is None:
                return False

            du = int(dist_sub[u])
            dp = dist_sub[p]
            if dp == "inf":
                return False

            if int(dp) + int(w) != du:
                return False

    return True


# =============================================================
# Task runner
# =============================================================

def main():
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression. Use print(...) to emit output; returns stdout.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Passed to exec(). Use only math + builtins exposed. Use print(...) to output.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit a JSON object mapping each graph name to {\"dist\": {...}, \"prev\": {...}}",
            "input_schema": {
                "type": "object",
                "properties": {
                    "answer": {
                        "description": "MUST be a dict like { 'G1': {'dist': {...}, 'prev': {...}}, ... } with distances using integers and 'inf' for unreachable, and prev using predecessor node or null"
                    }
                },
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    # Build the prompt with a simplified assignment
    graphs = test_graphs()
    G_snippet = json.dumps({k: {"nodes": v[0], "graph": v[1], "src": v[2]} for k, v in graphs.items()}, indent=2)

    prompt = (
        "You MUST use the provided tools: first call the python_expression tool to implement code, THEN call the submit_answer tool with the final JSON.\n"
        "Do NOT answer in prose; only the submit_answer tool is graded. If you do not call submit_answer, you FAIL.\n\n"
        "Implement Dijkstra's algorithm from scratch for the graphs below (non-negative edge weights). Some nodes may be unreachable.\n"
        "Your implementation must satisfy ALL of these requirements:\n"
        "  1) Return distances for ALL nodes in the provided node list; unreachable = infinity.\n"
        "  2) Use standard Dijkstra with a min-heap (non-negative weights).\n"
        "  3) On equal-length shortest paths, choose the predecessor that gives the lexicographically smallest immediate predecessor for the target node (tie-break on 'prev[v]').\n"
        "  4) Distances must be integers (weights are integers).\n"
        "  5) Output format is strict (see below).\n\n"
        "Hints:\n"
        "  • Use 'heapq' (already provided).\n"
        "  • Initialize: dist = {u: (0 if u==src else inf)} for all nodes; prev = {u: None} for all nodes.\n"
        "  • Main loop sketch:\n"
        "       h=[(0,src)]\n"
        "       while h:\n"
        "           d,u = heapq.heappop(h)\n"
        "           if d != dist[u]: continue  # stale\n"
        "           for v,w in graph.get(u, []):\n"
        "               nd = d + w\n"
        "               if nd < dist[v] or (nd == dist[v] and (prev[v] is None or u < prev[v])):\n"
        "                   dist[v] = nd; prev[v] = u; heapq.heappush(h, (nd, v))\n"
        "  • At the end, emit integers for distances and 'inf' (string) for infinity.\n\n"
        "Graphs (JSON: each has 'nodes', 'graph' (adj list), and 'src'):\n"
        f"{G_snippet}\n\n"
        "Your task (STRICT):\n"
        "  • Write Python in a SINGLE python_expression call that defines:\n"
        "        def solve(graphs_json):\n"
        "            # graphs_json matches the JSON above\n"
        "            # Return a dict mapping graph name -> { 'dist': {...}, 'prev': {...} }\n"
        "  • Distances must list ALL nodes; use the string 'inf' for infinity.\n"
        "  • Predecessors must list ALL nodes with either the predecessor node or null for None.\n"
        "  • Then call submit_answer with EXACTLY that dict. Example key shape:\n"
        "        { 'G1': {'dist': {...}, 'prev': {...}}, 'G2': {'dist': {...}, 'prev': {...}} }\n"
        "  • Printed output is not graded; only submit_answer is used.\n"
        "\nFinal tool call shape example (structure only): submit_answer({ 'G1': {'dist': {...}, 'prev': {...}}, 'G2': {'dist': {...}, 'prev': {...}} })\n\n"
        "Example template (schema only — not a full solution):\n"
        "    graphs = " + json.dumps({k: {"nodes": v[0], "graph": v[1], "src": v[2]} for k, v in graphs.items()}, indent=2).replace("\n", "\n    ") + "\n\n"
        "    def solve(graphs_json):\n"
        "        # Implement Dijkstra to satisfy ALL requirements.\n"
        "        # Return a dict mapping graph name -> {'dist': {...}, 'prev': {...}}\n"
        "        # Distances: integers, 'inf' string for unreachable. Prev: predecessor node or None.\n"
        "        pass  # TODO: implement Dijkstra here\n\n"
        "    # Compute your answer object and submit it via the tool (printed output is ignored):\n"
        "    ans = solve(graphs)\n"
        "    submit_answer(ans)\n"
    )

    expected = expected_answers()

    num_runs = 10
    successes = 0

    print(f"Running {num_runs} Dijkstra-fix RL task iterations...")
    print("=" * 60)

    for i in range(num_runs):
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=16,
            model="claude-3-5-haiku-latest",
            verbose=False,
        )

        ok = False
        parsed: dict[str, Any] | None = None
        if isinstance(result, dict):
            parsed = result
        elif isinstance(result, str):
            try:
                parsed = json.loads(result)
            except Exception:
                parsed = None

        ok = isinstance(parsed, dict) and validate_submission(parsed)

        if ok:
            print(f"✓ Run {i + 1}: SUCCESS")
            successes += 1
        else:
            print(f"✗ Run {i + 1}: FAILURE - Got {result}. Expected JSON with dist/prev for G1 and G2.")

    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Dijkstra Fix Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
