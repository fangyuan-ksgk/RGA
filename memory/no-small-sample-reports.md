---
name: no-small-sample-reports
description: Don't report or write up accuracy comparisons with too few items/discordant pairs; report only finished, powered runs
metadata:
  type: feedback
---
User (2026-11-10): "我们为啥在纠结<10题的正确性，这没有任何统计学意义".

**Why:** paired correctness comparisons on <~20 items (a handful of discordant pairs) can't reach significance; reporting them as findings (e.g. "pq worse" on 11 items, 4:0 p=.125) is noise dressed as results.

**How to apply:** in tick reports, for running experiments give only progress (n done / n planned, ETA), no win/loss numbers. Only state a result when the run is finished AND the sign test on discordant pairs gives p<~.05; otherwise say "不够下结论". Design runs with ≥60–80 items so ~10%-point gaps are detectable. Never put small-n results in the PDF. Related: [[rga-indexer-project]].
