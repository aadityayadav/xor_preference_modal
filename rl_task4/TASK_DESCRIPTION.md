## Test Description
This task evaluates whether the model can correctly implement Dijkstra’s algorithm from scratch and return results in a strict JSON schema. The graphs include zero-weight edges, ties requiring lexicographic tie-breaking, and unreachable nodes. The model must use the provided tools (python_expression to write code and submit_answer to return results), and success depends entirely on producing the required {dist, prev} structure for each graph.

## Test Prompt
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


## Test Result
Running 10 Dijkstra-fix RL task iterations...
============================================================
✗ Run 1: FAILURE - Got {'G1': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 5, 'Z': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'B', 'D': 'C', 'E': 'D', 'F': 'E', 'Z': None}}, 'G2': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 3, 'F': 3, 'G': 4, 'H': 4, 'X': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'A', 'D': 'B', 'E': 'B', 'F': 'E', 'G': 'F', 'H': 'G', 'X': None}}}. Expected JSON with dist/prev for G1 and G2.
✗ Run 2: FAILURE - Got {'G1': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 5, 'Z': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'B', 'D': 'C', 'E': 'D', 'F': 'E', 'Z': None}}, 'G2': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 2, 'G': 3, 'H': 3, 'X': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'A', 'D': 'B', 'E': 'B', 'F': 'D', 'G': 'F', 'H': 'G', 'X': None}}}. Expected JSON with dist/prev for G1 and G2.
✗ Run 3: FAILURE - Got {'G1': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 5, 'Z': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'B', 'D': 'C', 'E': 'D', 'F': 'E', 'Z': None}}, 'G2': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 2, 'G': 3, 'H': 3, 'X': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'A', 'D': 'B', 'E': 'B', 'F': 'D', 'G': 'F', 'H': 'G', 'X': None}}}. Expected JSON with dist/prev for G1 and G2.
✓ Run 4: SUCCESS
✗ Run 5: FAILURE - Got None. Expected JSON with dist/prev for G1 and G2.
✓ Run 6: SUCCESS
✗ Run 7: FAILURE - Got {'G1': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 5, 'Z': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'B', 'D': 'C', 'E': 'D', 'F': 'E', 'Z': None}}, 'G2': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 2, 'G': 3, 'H': 3, 'X': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'A', 'D': 'B', 'E': 'B', 'F': 'D', 'G': 'F', 'H': 'G', 'X': None}}}. Expected JSON with dist/prev for G1 and G2.
✓ Run 8: SUCCESS
✓ Run 9: SUCCESS
✗ Run 10: FAILURE - Got {'G1': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 5, 'Z': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'B', 'D': 'C', 'E': 'D', 'F': 'E', 'Z': None}}, 'G2': {'dist': {'A': 0, 'B': 1, 'C': 1, 'D': 2, 'E': 2, 'F': 2, 'G': 3, 'H': 3, 'X': 'inf'}, 'prev': {'A': None, 'B': 'A', 'C': 'A', 'D': 'B', 'E': 'C', 'F': 'D', 'G': 'F', 'H': 'G', 'X': None}}}. Expected JSON with dist/prev for G1 and G2.

============================================================
Dijkstra Fix Results:
  Passed: 4/10
  Failed: 6/10
  Pass Rate: 40.0%
============================================================