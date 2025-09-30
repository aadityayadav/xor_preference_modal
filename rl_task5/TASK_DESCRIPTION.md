## Test Description
The model must implement an LRU (Least Recently Used) cache and compute results for three scenarios (S1–S3). For each scenario, it receives a cache capacity and an access sequence. Starting from an empty cache, it must simulate LRU exactly: count hits (access to an item already in cache), perform evictions only when inserting into a full cache (removing the LRU item), and maintain the cache order from LRU → MRU after every access. The final answer must be submitted via submit_answer as a json.

## Test Prompt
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


## Test Results
Running 10 LRU RL task iterations...
============================================================
✗ Run 1: FAILURE - Got {'S1': {'hits': 6, 'evictions': 10, 'final_cache': [7, 2, 1]}, 'S2': {'hits': 14, 'evictions': 17, 'final_cache': [11, 3, 2, 10]}}. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}
✓ Run 2: SUCCESS - {'S1': {'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, 'S2': {'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}}
✗ Run 3: FAILURE - Got {'S1': {'hits': 6, 'evictions': 8, 'final_cache': [3, 2, 1]}, 'S2': {'hits': 12, 'evictions': 16, 'final_cache': [3, 2, 11, 1]}}. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}
✗ Run 4: FAILURE - Got None. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}
✗ Run 5: FAILURE - Got None. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}
✓ Run 6: SUCCESS - {'S1': {'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, 'S2': {'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}}
✗ Run 7: FAILURE - Got {'S1': {'hits': 7, 'evictions': 10, 'final_cache': [3, 7, 1]}, 'S2': {'hits': 12, 'evictions': 13, 'final_cache': [2, 3, 11, 1]}}. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}
✗ Run 8: FAILURE - Got {'S1': {'hits': 5, 'evictions': 6, 'final_cache': [3, 2, 1]}, 'S2': {'hits': 16, 'evictions': 10, 'final_cache': [2, 3, 11, 1]}}. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}
✗ Run 9: FAILURE - Got {'S1': {'hits': 8, 'evictions': 8, 'final_cache': [1, 2, 3]}, 'S2': {'hits': 13, 'evictions': 14, 'final_cache': [3, 2, 1, 11]}}. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}
✗ Run 10: FAILURE - Got {'S1': {'hits': 7, 'evictions': 10, 'final_cache': [3, 7, 2]}, 'S2': {'hits': 14, 'evictions': 15, 'final_cache': [3, 11, 2, 1]}}. Expected S1={'hits': 10, 'evictions': 7, 'final_cache': [3, 2, 1]}, S2={'hits': 13, 'evictions': 10, 'final_cache': [10, 2, 11, 3]}

============================================================
LRU Results:
  Passed: 2/10
  Failed: 8/10
  Pass Rate: 20.0%
============================================================