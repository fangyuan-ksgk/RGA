---
name: attention-not-causation
description: The project's core principle (user, 2026-12-22) and what it implies for which baselines count as real opponents
metadata:
  type: project
---

User: "The principle of this project is simple: attention != causation. From that, SparDA is not a proper opponent."

**Why:** SparDA, like DSA, trains its indexer to imitate attention scores; it is the same class as the DSA baseline we already have.

**How to apply:** Frame the RGA story around this principle. Do not propose SparDA as a separate opponent; DSA already represents attention imitation. My inference (not the user's words): the real rivals are methods trained from the loss, SAS (arXiv 2609.13141) and DashAttention (2605.18753). Related: [[rga-indexer-project]], [[headline-result]].
