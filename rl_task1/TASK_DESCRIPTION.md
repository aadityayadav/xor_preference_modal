## Test Description
In this task, the model is asked to solve a derivative based math problem using the python_expression tool, then return its result through submit_answer. It’s designed as a warm-up case to check whether the agent can follow the loop correctly: perform calculations in Python, capture the correct numeric output, and call the submission tool with the final answer. Failures usually come from forgetting to call submit_answer, misformatting the output, or making a simple arithmetic mistake.

## Test Prompt
"Let f(x) = x**3 * math.sin(x) + 2 * math.e**(-x).\n"
"Compute numerical estimates of f'(x) using the 4th-order central difference formula\n"
"    f'(x) ≈ ( -f(x+2h) + 8*f(x+h) - 8*f(x-h) + f(x-2h) ) / (12*h)\n"
"for the three points and step sizes: (x=0.25, h=5e-4), (x=1.0, h=1e-5), (x=1.75, h=2e-4).\n"
"Then return the MEDIAN of the three derivative estimates, rounded to 6 decimal places.\n"
"Use ONLY the python_expression tool to compute the values (use the provided math module),\n"
"print the three intermediate derivative estimates in ascending x order (one per line),\n"
"then call submit_answer with the final median as a float with 6 decimal digits."


## Test Result
Running 10 derivative test iterations...
============================================================
✗ Run 1: FAILURE - Got None, expected median ≈ 2.3289563779 (rounded to 6 dp; tol=5e-05)
✓ Run 2: SUCCESS - Got 2.328956 (|err| ≤ 5e-05)
✗ Run 3: FAILURE - Got None, expected median ≈ 2.3289563779 (rounded to 6 dp; tol=5e-05)
✓ Run 4: SUCCESS - Got 2.328956 (|err| ≤ 5e-05)
✗ Run 5: FAILURE - Got None, expected median ≈ 2.3289563779 (rounded to 6 dp; tol=5e-05)
✓ Run 6: SUCCESS - Got 2.328956 (|err| ≤ 5e-05)
✗ Run 7: FAILURE - Got None, expected median ≈ 2.3289563779 (rounded to 6 dp; tol=5e-05)
✗ Run 8: FAILURE - Got None, expected median ≈ 2.3289563779 (rounded to 6 dp; tol=5e-05)
✗ Run 9: FAILURE - Got None, expected median ≈ 2.3289563779 (rounded to 6 dp; tol=5e-05)
✗ Run 10: FAILURE - Got None, expected median ≈ 2.3289563779 (rounded to 6 dp; tol=5e-05)

============================================================
Derivative Test Results:
  Passed: 3/10
  Failed: 7/10
  Pass Rate: 30.0%
============================================================