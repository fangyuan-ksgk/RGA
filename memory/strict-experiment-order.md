---
name: strict-experiment-order
description: "Run experiments strictly in the report's step order, smaller model first; finish a step before starting the next"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 99199e9f-ceb3-4aa3-8dc2-9ba9c9469a63
  modified: 2026-11-22T10:32:19.037Z
---

Run experiments strictly in the order the report (protocol/rga_plan.pdf) presents them. Finish step N for every model before starting step N+1, even if step N takes forever. Within a step, always do the smaller model (4B) before the bigger one (8B). Extras that are not plan steps (e.g. the dynamic-budget work) go after the plan steps.

**Why:** The user said "we strictly perform experiment in order of their presentation in the report", "complete 1 before we go to 2 like always, even if step 1 takes forever", and "always do it on smaller model before getting onto the bigger ones" (2026-11-22). I had started 8B step-4 evals before the 8B step-3 evals.

**How to apply:** When writing a chain, order the jobs by step, then by model size, then in the order the report lists them within the step. Never jump ahead to get to headline numbers sooner. Related: [[rga-indexer-project]], [[keep-gpu-busy]].
