---
name: headline-metric-min-k
description: RGA project headline claim = fewest selected tokens (k) that still match full-attention accuracy, vs DSA and other baselines
metadata:
  type: feedback
---
The improvement to show is how few tokens (k per layer) the indexer needs to reach full-attention task accuracy (paired test n.s.), compared against baselines such as DSA (attention-score-trained indexer), window/StreamingLLM, Quest.

**Why:** user (2026-11-16): "we need to compare against baselines like DSA etc." / "the improvement will be on how few tokens we need to achieve predictive matching".

**How to apply:** for every task, report accuracy-vs-k for ours and each baseline under identical data/init/steps/eval; the headline number is the minimal matching k. See [[rga-indexer-project]].

Finding 2026-11-17: per-layer allocation (mid layers 9-20 big, rest small) is the main token saver and is indexer-agnostic — DSA matches full at the same ~128 avg keys (8B) and ~144 (4B, where DSA beat ours). Our edge over DSA holds only at uniform small k on math. Don't claim our objective is the source of the savings.
