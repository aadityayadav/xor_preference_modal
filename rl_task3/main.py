import json
import math
import re
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict

from anthropic import Anthropic
from anthropic.types import MessageParam, ToolUnionParam


###############################################################################
# Tools
###############################################################################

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
    """Strictly require a dict with keys 'indices' and 'final_tokens'. Otherwise, do not submit."""
    if not isinstance(answer, dict) or "indices" not in answer or "final_tokens" not in answer:
        # Return with no answer so the agent can correct and try again within the loop
        return {"answer": None, "submitted": False, "error": "submit_answer expects {'indices': [...], 'final_tokens': <float>}"}  # type: ignore[typeddict-item]
    return {"answer": answer, "submitted": True}


###############################################################################
# Agent loop
###############################################################################

def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable],
    max_steps: int = 6,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools, returning ONLY the value passed to submit_answer (or None if not submitted).
    """
    client = Anthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]
    # last_printed_payload and used_fallback removed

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
                        # Accept either a dict with key 'expression' or a raw string as the expression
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
                                print("\nInput:")
                                print("```")
                                for line in expr.split("\n"):
                                    print(f"{line}")
                                print("```")
                            try:
                                result = tool_handlers[tool_name](expr)
                            except Exception as e:
                                result = {"result": None, "error": f"python_expression handler error: {e}"}
                            if verbose:
                                print("\nOutput:")
                                print("```")
                                print(result)
                                print("```")

                    elif tool_name == "submit_answer":
                        # Accept dict with 'answer', or try to coerce other simple payloads
                        answer_payload = None
                        if isinstance(tool_input, dict) and "answer" in tool_input:
                            answer_payload = tool_input["answer"]
                        elif isinstance(tool_input, (list, str, int, float)):
                            # Some models pass the raw answer as the tool input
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
                            submitted_answer = result.get("answer") if isinstance(result, dict) else None

                    else:
                        # Unknown tool; try to call handler defensively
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

            # Fallback and printing-only check removed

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


###############################################################################
# Time-varying refill rate helper
###############################################################################

def rate_at(t: float) -> float:
    """Piecewise-constant refill rate r(t).
    r = 0.80 for t <= 1.00
    r = 0.50 for 1.00 < t <= 2.00
    r = 1.05 for t > 2.00
    """
    if t <= 1.0:
        return 0.80
    if t <= 2.0:
        return 0.50
    return 1.05

# Exact integral of r(t) dt over (t0, t1], splitting at 1.0 and 2.0 boundaries
def integrate_rate(t0: float, t1: float) -> float:
    """Exact integral of r(t) dt over (t0, t1], splitting at 1.0 and 2.0 boundaries."""
    if t1 < t0:
        return 0.0
    cuts = [t0, 1.0, 2.0, t1]
    # keep only cuts strictly inside (t0, t1), then add endpoints
    segs = [t0]
    for c in (1.0, 2.0):
        if t0 < c <= t1:
            segs.append(c)
    segs.append(t1)
    total = 0.0
    for a, b in zip(segs[:-1], segs[1:]):
        if b <= a:
            continue
        total += rate_at(b) * (b - a)
    return total


###############################################################################
# Advanced grader: token bucket + sliding window cap + consecutive cap + refractory period + r(t)
# Window rule: at most K allows within any rolling window of length W seconds (inclusive: t_j within [t_i - W, t_i]).
# Consecutive cap: at most M consecutive ALLOWs.
# Refractory: after an ALLOW that leaves tokens < REF_THRESH, any request within DELTA seconds is forced DROP.
###############################################################################

def allowed_indices_advanced(
    timestamps: list[float],
    costs: list[float],
    capacity: float,
    initial_tokens: float,
    window: float,
    k_per_window: int,
    consec_cap: int,
    refractory_thresh: float,
    refractory_delta: float,
    global_quota: int,
) -> tuple[list[int], float]:
    tokens = min(capacity, max(0.0, initial_tokens))
    allowed: list[int] = []
    prev_t = timestamps[0] if timestamps else 0.0
    consec = 0
    last_allow_time = -1e9
    quota_used = 0
    for i, t in enumerate(timestamps):
        # refill using exact integral of r(t) over (prev_t, t]
        tokens = min(capacity, tokens + integrate_rate(prev_t, t))

        # per-request cost
        cost_i = float(costs[i]) if i < len(costs) else 1.0
        if cost_i < 0:
            cost_i = 0.0

        # sliding-window cap: count prior allows within [t - window, t]
        recent = 0
        for j in reversed(allowed):
            if t - timestamps[j] <= window:
                recent += 1
            else:
                break

        # refractory rule: after a low-token ALLOW, enforce cooldown
        in_refractory = (t - last_allow_time) < refractory_delta and tokens < refractory_thresh

        can_bucket = tokens >= cost_i
        can_window = recent < k_per_window
        can_consec = consec < consec_cap
        can_refractory = not in_refractory

        if can_bucket and can_window and can_consec and can_refractory and (quota_used < global_quota):
            tokens -= cost_i
            allowed.append(i)
            quota_used += 1
            consec += 1
            last_allow_time = t
        else:
            consec = 0  # break consecutive streak on any drop
        prev_t = t
    return allowed, tokens


###############################################################################
# RL Task: Token Bucket Rate Limiting (Candidate Indices)
###############################################################################

# (legacy, unused in the current task)
def token_bucket_allowed_indices(timestamps: list[float], costs: list[float], capacity: float, refill_rate: float, initial_tokens: float) -> list[int]:
    """
    Continuous-time token bucket:
      - tokens start at initial_tokens (clamped to capacity)
      - before each request at t_i, refill: tokens = min(capacity, tokens + refill_rate * (t_i - t_{i-1}))
      - allow a request if tokens >= cost_i, then tokens -= cost_i
      - disallow otherwise (tokens unchanged)
    No rounding; real-valued tokens.
    """
    tokens = min(capacity, max(0.0, initial_tokens))
    allowed: list[int] = []
    prev_t = timestamps[0] if timestamps else 0.0
    for i, t in enumerate(timestamps):
        # refill based on elapsed time since previous timestamp
        elapsed = t - prev_t
        if elapsed < 0:
            # out-of-order; treat as zero elapsed
            elapsed = 0.0
        tokens = min(capacity, tokens + refill_rate * elapsed)

        cost_i = float(costs[i]) if i < len(costs) else 1.0
        if cost_i < 0:
            cost_i = 0.0
        if cost_i > capacity:
            # impossible to ever allow this request; skip decision quickly
            cost_i = capacity + 1.0

        # decision
        if tokens >= cost_i:
            tokens -= cost_i
            allowed.append(i)
        # else: drop
        prev_t = t
    return allowed


def parse_candidates_from_text(s: str) -> list[int] | None:
    """Try to parse a JSON array of ints OR a comma/space separated line of ints from stdout text."""
    s = s.strip()
    # Try JSON first
    try:
        as_json = json.loads(s)
        if isinstance(as_json, list) and all(isinstance(k, (int, float)) for k in as_json):
            return [int(k) for k in as_json]
    except Exception:
        pass
    # Fallback: grab the last line and parse ints
    last_line = s.splitlines()[-1].strip()
    nums = re.findall(r"-?\d+", last_line)
    if nums:
        return [int(n) for n in nums]
    return None


def main():
    # Define tools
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
            "description": "Submit a JSON object: {\"indices\": [...], \"final_tokens\": <float rounded to 3 dp>}",
            "input_schema": {
                "type": "object",
                "properties": {
                    "answer": {
                        "description": "MUST be a dict with keys 'indices' (list[int]) and 'final_tokens' (float rounded to 3 dp)"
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

    # Problem instance (tunable for difficulty)
    capacity = 2.4
    initial_tokens = 0.0
    timestamps = [
        0.00, 0.12, 0.24, 0.36, 0.48, 0.60, 0.90, 1.05, 1.06, 1.40, 1.55, 1.99, 2.05, 2.06, 2.25, 2.70
    ]
    costs = [
        0.9,  1.0,  0.6,  1.4,  0.7,  1.2,  1.0,  1.5,  0.8,  1.0,  1.3,  0.9,  1.6,  0.6,  1.1,  1.0
    ]
    window = 0.45
    k_per_window = 2
    consec_cap = 2
    refractory_thresh = 0.5
    refractory_delta = 0.12
    global_quota = 6

    # Compose prompt tightly aligned with grader
    prompt = (
        "Implement a rate limiter that combines multiple constraints and compute which requests are allowed.\n"
        "Rules (continuous time, no rounding):\n"
        f"  • Capacity C = {capacity} tokens; initial tokens T0 = {initial_tokens}.\n"
        f"  • Requests occur at times (seconds): {timestamps}\n"
        f"  • Each request i consumes cost[i] tokens if allowed. Costs: {costs}\n"
        "  • Refill BEFORE each request using a time-varying rate r(t): r=0.80 for t≤1.00; r=0.50 for 1.00<t≤2.00; r=1.05 for t>2.00.\n"
        "    IMPORTANT: When an interval (t_{i-1}, t_i] crosses t=1.0 or t=2.0, you MUST split the interval and integrate r(t) exactly over each sub-interval,\n"
        "    i.e., tokens += ∫_{t_{i-1}}^{t_i} r(t) dt, then clamp tokens to [0, C].\n"
        "  • A request is ALLOWED iff ALL hold: (1) tokens ≥ cost[i]; (2) at most K allows in any rolling W-second window;\n"
        "    (3) no more than M consecutive ALLOWs; (4) if the previous ALLOW left tokens < REF_THRESH, then any request within\n"
        "    REF_DELTA seconds after that ALLOW must be DROPPED (refractory); (5) a GLOBAL QUOTA of at most Q total ALLOWs.\n"
        f"  • Parameters: W={window}, K={k_per_window}, M={consec_cap}, REF_THRESH={refractory_thresh}, REF_DELTA={refractory_delta}, Q={global_quota}.\n\n"
        "Your task (STRICT):\n"
        "  1) In a SINGLE python_expression tool call, write Python code that defines\n"
        "     simulate(timestamps, costs, C, T0, W, K, M, REF_THRESH, REF_DELTA, Q) -> (indices, final_tokens) and computes the final result.\n"
        "  2) Then you MUST call the submit_answer tool with a JSON object of the form {\"indices\": [...], \"final_tokens\": <float rounded to 3 dp>}.\n"
        "\nExample you can copy:\n"
        "    def simulate(timestamps, costs, C, T0, W, K, M, REF_THRESH, REF_DELTA, Q):\n"
        "        # your code here\n"
        "        return idx, tok\n\n"
        "    idx, tok = simulate(timestamps, costs, C, T0, W, K, M, REF_THRESH, REF_DELTA, Q)\n"
        "    submit_answer({\"indices\": idx, \"final_tokens\": round(tok, 3)})\n"
    )

    # Ground truth from our reference grader
    expected_allowed, expected_final_tokens = allowed_indices_advanced(
        timestamps, costs, capacity, initial_tokens, window, k_per_window, consec_cap, refractory_thresh, refractory_delta, global_quota
    )

    # Runner
    num_runs = 10
    successes = 0

    print(f"Running {num_runs} token-bucket RL task iterations...")
    print("=" * 60)

    for i in range(num_runs):
        result = run_agent_loop(
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            max_steps=8,
            model="claude-3-5-haiku-latest",
            verbose=False,
        )

        # Expect a JSON object: {"indices": [...], "final_tokens": <float>}
        parsed_indices: list[int] | None = None
        parsed_final: float | None = None
        if isinstance(result, dict):
            try:
                if "indices" in result and "final_tokens" in result:
                    if isinstance(result["indices"], list):
                        parsed_indices = [int(x) for x in result["indices"]]
                    parsed_final = float(result["final_tokens"])
            except Exception:
                parsed_indices, parsed_final = None, None
        elif isinstance(result, str):
            try:
                obj = json.loads(result)
                if isinstance(obj, dict) and "indices" in obj and "final_tokens" in obj:
                    if isinstance(obj["indices"], list):
                        parsed_indices = [int(x) for x in obj["indices"]]
                    parsed_final = float(obj["final_tokens"])
            except Exception:
                parsed_indices, parsed_final = None, None
        # Round the expected final tokens to 3 dp for the requirement
        expected_final_rounded = float(f"{expected_final_tokens:.3f}")
        ok = (
            (parsed_indices == expected_allowed)
            and (parsed_final is not None and float(f"{parsed_final:.3f}") == expected_final_rounded)
            and (result is not None)
        )

        if ok:
            print(f"✓ Run {i + 1}: SUCCESS - indices {parsed_indices} (expected {expected_allowed}); final_tokens {parsed_final:.3f} (expected {expected_final_rounded:.3f})")
            successes += 1
            continue
        else:
            print(
                f"✗ Run {i + 1}: FAILURE - Got {result} (parsed indices={parsed_indices}, final_tokens={parsed_final}); expected indices={expected_allowed}, final_tokens≈{expected_final_rounded:.3f}"
            )

    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Token Bucket Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
