## Test Description
This task challenges the model to implement a token-bucket style rate limiter with multiple interacting constraints: a piecewise time-varying refill rate, per-request token costs, sliding-window and consecutive allow caps, a refractory cooldown, and a global quota. The agent must simulate the process exactly (including integration across boundary points) and then return the allowed request indices along with the final token balance, rounded to three decimals, in a strict JSON format via submit_answer.

## Test Prompt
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


## Test Result
Running 10 token-bucket RL task iterations...
============================================================
✗ Run 1: FAILURE - Got None (parsed indices=None, final_tokens=None); expected indices=[8, 15], final_tokens≈0.235
✗ Run 2: FAILURE - Got {'indices': [0, 2, 4, 5, 7, 9, 11, 14], 'final_tokens': 0.5} (parsed indices=[0, 2, 4, 5, 7, 9, 11, 14], final_tokens=0.5); expected indices=[8, 15], final_tokens≈0.235
✗ Run 3: FAILURE - Got None (parsed indices=None, final_tokens=None); expected indices=[8, 15], final_tokens≈0.235
✗ Run 4: FAILURE - Got {'indices': [8, 11, 13, 15], 'final_tokens': 0.165} (parsed indices=[8, 11, 13, 15], final_tokens=0.165); expected indices=[8, 15], final_tokens≈0.235
✗ Run 5: FAILURE - Got None (parsed indices=None, final_tokens=None); expected indices=[8, 15], final_tokens≈0.235
✓ Run 6: SUCCESS - indices [8, 15] (expected [8, 15]); final_tokens 0.235 (expected 0.235)
✗ Run 7: FAILURE - Got None (parsed indices=None, final_tokens=None); expected indices=[8, 15], final_tokens≈0.235
✗ Run 8: FAILURE - Got None (parsed indices=None, final_tokens=None); expected indices=[8, 15], final_tokens≈0.235
✗ Run 9: FAILURE - Got None (parsed indices=None, final_tokens=None); expected indices=[8, 15], final_tokens≈0.235
✗ Run 10: FAILURE - Got None (parsed indices=None, final_tokens=None); expected indices=[8, 15], final_tokens≈0.235

============================================================
Token Bucket Results:
  Passed: 1/10
  Failed: 9/10
  Pass Rate: 10.0%
============================================================