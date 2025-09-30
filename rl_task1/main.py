import json
import math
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
        # Whitelisted globals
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
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}


def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable],
    max_steps: int = 5,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools, returning the submitted answer (if any).
    """
    client = Anthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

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

            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


def true_derivative(x: float) -> float:
    """
    Analytical derivative of f(x)=x^3*sin(x) + 2*e^{-x} at arbitrary x:
        f'(x) = 3x^2*sin x + x^3*cos x - 2*e^{-x}
    """
    return 3 * x * x * math.sin(x) + (x ** 3) * math.cos(x) - 2 * math.e ** (-x)


def main():
    # Tools (same structure as main.py)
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

    # Task: Numerically estimate f'(x) at multiple points with 4th-order central difference and median
    prompt = (
        "Let f(x) = x**3 * math.sin(x) + 2 * math.e**(-x).\n"
        "Compute numerical estimates of f'(x) using the 4th-order central difference formula\n"
        "    f'(x) ≈ ( -f(x+2h) + 8*f(x+h) - 8*f(x-h) + f(x-2h) ) / (12*h)\n"
        "for the three points and step sizes: (x=0.25, h=5e-4), (x=1.0, h=1e-5), (x=1.75, h=2e-4).\n"
        "Then return the MEDIAN of the three derivative estimates, rounded to 6 decimal places.\n"
        "Use ONLY the python_expression tool to compute the values (use the provided math module),\n"
        "print the three intermediate derivative estimates in ascending x order (one per line),\n"
        "then call submit_answer with the final median as a float with 6 decimal digits."
    )

    # Ground truth (analytic) per-point and median; grading is on the rounded median
    xs = [0.25, 1.0, 1.75]
    hs = [5e-4, 1e-5, 2e-4]  # used only for the prompt; analytic truth ignores h
    truths = [true_derivative(x) for x in xs]
    # median of three values
    sorted_truths = sorted(truths)
    expected_median = sorted_truths[1]

    # Because agent must round to 6 decimals, accept values within 5e-5 of the correctly rounded median
    tolerance = 5e-5

    # Run multiple times to estimate pass rate
    num_runs = 10
    successes = 0

    print(f"Running {num_runs} derivative test iterations...")
    print("=" * 60)

    for i in range(num_runs):
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=6,
            model="claude-3-5-haiku-latest",
            verbose=False,
        )

        ok = False
        try:
            # Accept either float or str convertible to float
            val = float(result) if result is not None else None
            if val is not None:
                # enforce 6-decimal rounding requirement
                rounded_val_str = f"{val:.6f}"
                val_rounded = float(rounded_val_str)
                expected_rounded = float(f"{expected_median:.6f}")
                ok = abs(val_rounded - expected_rounded) <= tolerance
        except Exception:
            ok = False

        if ok:
            print(f"✓ Run {i + 1}: SUCCESS - Got {result} (|err| ≤ {tolerance})")
            successes += 1
        else:
            print(
                f"✗ Run {i + 1}: FAILURE - Got {result}, expected median ≈ {expected_median:.10f} (rounded to 6 dp; tol={tolerance})"
            )

    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Derivative Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()