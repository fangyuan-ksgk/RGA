---
name: headline-result
description: "\"Headline result\" = 8B MATH min-keys finding (RGA>RGA matches full at 61 keys/layer; DSA>DSA never, up to 273); it has its own report section"
metadata:
  type: project
---

When the user says "headline result" they mean (named 2026-11-23): Qwen3-8B on MATH (1000 held-out, full 49.8%), RGA>RGA matches full attention at 61 keys/layer (k16+kb96, both seeds), while DSA>DSA stays significantly below full at every budget up to 273 keys/layer and trails RGA by 4-8 points at every budget.

**Why:** The user liked it and asked that it go into the report under that name.

**How to apply:** It lives in the "Headline result" section at the top of protocol/rga_plan.pdf (data: `headline` key in protocol/plan_results.json, rendered by protocol/make_plan.py). Update its rows/note as step 5 finishes (ladder kb48/kb32, Quest/window baselines). Related: [[rga-indexer-project]], [[headline-metric-min-k]].
