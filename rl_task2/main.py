# second_local_min_test.py
import json
import math
import re
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict

from anthropic import Anthropic
from anthropic.types import MessageParam, ToolUnionParam


class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    """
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
    return {"answer": answer, "submitted": True}


def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable],
    max_steps: int = 6,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools, returning a tuple (submitted answer, used_fallback).
    """
    client = Anthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]
    last_printed_number: float | None = None
    used_fallback: bool = False

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = client.messages.create(
            model=model, max_tokens=1000, tools=tools, messages=messages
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

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    if tool_name == "python_expression":
                        assert isinstance(tool_input, dict) and "expression" in tool_input
                        if verbose:
                            print("\nInput:")
                            print("```")
                            for line in tool_input["expression"].split("\n"):
                                print(f"{line}")
                            print("```")
                        result = handler(tool_input["expression"])
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                        # Attempt to parse the last printed numeric value from stdout
                        try:
                            stdout_text = ""
                            if isinstance(result, dict) and "result" in result and isinstance(result["result"], str):
                                stdout_text = result["result"]
                            # Regex to capture floats/ints incl. scientific notation
                            nums = re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?", stdout_text)
                            if nums:
                                last_printed_number = float(nums[-1])
                        except Exception:
                            pass
                    elif tool_name == "submit_answer":
                        assert isinstance(tool_input, dict) and "answer" in tool_input
                        result = handler(tool_input["answer"])
                        submitted_answer = result["answer"]
                    else:
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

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

            # Fallback: if the agent did not call submit_answer but printed a numeric value, use it.
            if submitted_answer is None and last_printed_number is not None:
                if verbose:
                    print(f"\nNo submit_answer call detected; using last printed value: {last_printed_number}")
                submitted_answer = last_printed_number
                used_fallback = True

            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer, used_fallback
        else:
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None, used_fallback


# ---------- Ground truth computation for grading ----------

def f(x: float) -> float:
    return math.sin(5 * x) + 0.2 * x * x


def finite_diff_prime(x: float, h: float = 1e-6) -> float:
    # 5-point stencil derivative for stability in grading
    return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / (12*h)


def find_local_minima(a: float, b: float) -> list[tuple[float, float]]:
    """
    Rough pass: scan a dense grid, find intervals with derivative sign changes
    ( + -> - ), then refine each candidate by a short 1D search (golden-section).
    Returns list of (x*, f(x*)) for local minima in [a,b].
    """
    # coarse scan
    N = 4000
    xs = [a + (b - a) * i / N for i in range(N + 1)]
    d = [finite_diff_prime(x) for x in xs]

    candidates = []
    for i in range(1, len(xs) - 1):
        if d[i - 1] > 0 and d[i + 1] < 0:
            candidates.append(xs[i])

    # golden-section refinement
    def golden_min(left, right, iters=40):
        gr = (math.sqrt(5) - 1) / 2  # 0.618...
        c = right - gr * (right - left)
        d_ = left + gr * (right - left)
        fc = f(c)
        fd = f(d_)
        for _ in range(iters):
            if fc < fd:
                right = d_
                d_ = c
                fd = fc
                c = right - gr * (right - left)
                fc = f(c)
            else:
                left = c
                c = d_
                fc = fd
                d_ = left + gr * (right - left)
                fd = f(d_)
        x_star = (left + right) / 2
        return x_star, f(x_star)

    mins = []
    for xc in candidates:
        L = max(a, xc - 0.1)
        R = min(b, xc + 0.1)
        x_star, fx = golden_min(L, R)
        # de-duplicate close minima
        if all(abs(x_star - xm) > 1e-3 for xm, _ in mins):
            mins.append((x_star, fx))

    # Include boundary minima if they happen to be local mins
    for xb in (a, b):
        # check by small neighborhood
        h = 1e-4
        if xb == a:
            if f(xb + h) > f(xb):
                mins.append((xb, f(xb)))
        else:
            if f(xb - h) > f(xb):
                mins.append((xb, f(xb)))

    # sort by x then prune near-duplicates again
    mins.sort(key=lambda t: t[0])
    dedup = []
    for x_, fx in mins:
        if not dedup or abs(x_ - dedup[-1][0]) > 1e-3:
            dedup.append((x_, fx))
    mins = dedup

    # sort by value (ascending) for ranking
    mins.sort(key=lambda t: t[1])
    return mins


def ground_truth_second_lowest(a=-1.0, b=2.0) -> float:
    mins = find_local_minima(a, b)
    if len(mins) < 2:
        # Fallback: if only one minimum detected (unlikely), nudge function slightly
        return mins[0][0]
    # second-lowest by function value
    return mins[1][0]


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
            "description": "Submit the final numerical answer",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "Final numeric answer (float)"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    # Task prompt (do not mention the ground-truth method)
    prompt = (
        "Consider the function f(x) = sin(5x) + 0.2*x**2 on the interval [-1, 2].\n"
        "Your task: From the CANDIDATE SET Xs = [-0.90, -0.40, 0.42, 0.93, 1.57],\n"
        "find the x in this set whose f(x) is the SECOND-LOWEST VALUE (i.e., rank by f(x), not by x).\n"
        "Instructions:\n"
        "  • Use ONLY the python_expression tool to compute f(x) at each candidate.\n"
        "  • Print a sorted table of pairs (x, f(x)) by ascending f(x), one per line.\n"
        "  • Then return the x corresponding to the second-lowest f(x).\n"
        "  • Round the final x to 5 decimal places and call submit_answer with that rounded float.\n"
    )

    # Ground truth and grading settings, restricted to the provided candidate set
    candidate_xs = [-0.90, -0.40, 0.42, 0.93, 1.57]
    ranked = sorted([(x, f(x)) for x in candidate_xs], key=lambda t: t[1])
    expected_x = ranked[1][0]  # second-lowest by f(x)
    # enforce 5-decimal rounding; accept small numeric deviations after rounding
    x_tol_after_round = 5e-3  # fairly tight; adjust if needed

    num_runs = 10
    successes = 0
    fallback_uses = 0

    print(f"Running {num_runs} second-lowest-in-candidate-set test iterations...")
    print("=" * 60)

    for i in range(num_runs):
        result, used_fallback = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=6,
            model="claude-3-5-haiku-latest",
            verbose=False,
        )

        if used_fallback:
            fallback_uses += 1

        ok = False
        try:
            val = float(result) if result is not None else None
            if val is not None:
                # enforce rounding to 5 dp
                rounded_val_str = f"{val:.5f}"
                val_rounded = float(rounded_val_str)
                expected_rounded = float(f"{expected_x:.5f}")
                ok = abs(val_rounded - expected_rounded) <= x_tol_after_round
        except Exception:
            ok = False

        if ok:
            note = " [fallback used: submit_answer missing]" if used_fallback else ""
            print(f"✓ Run {i + 1}: SUCCESS - Got {result} (target ≈ {expected_x:.5f}){note}")
            successes += 1
        else:
            note = " [fallback used: submit_answer missing]" if used_fallback else ""
            print(
                f"✗ Run {i + 1}: FAILURE - Got {result}, expected candidate x ≈ {expected_x:.5f} "
                f"(rounded to 5 dp; tol={x_tol_after_round}){note}"
            )

    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Second-Local-Min Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Fallback used: {fallback_uses}/{num_runs} runs (agent omitted submit_answer)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()