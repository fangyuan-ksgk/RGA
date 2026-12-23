---
name: server-migration-2026-12
description: Where everything lives after the 2026-12-23 server shutdown (GitHub repo RGA, releases) and what to do next
metadata:
  type: project
---
The old server went down around 2026-12-23. Code, slim results, memory and agy skill are in the GitHub repo `fangyuan-ksgk/RGA`; `HANDOFF.md` there is the work list, `README.md` the setup and recipe. Checkpoints and training traces are assets of its releases `ckpt-v3` and `data-v3` (`env/restore.sh` downloads them).

Checkpoints are also public on Hugging Face at `Ksgk-fy/RGA`.

**Why:** the user approved making that HF repo public on 2026-12-23 because private storage was full. On the same day the user also asked for the GitHub repo to be made public, so everything pushed there (memory included) is public: never commit private content.
**How to apply:** clone to `~/rga_evict`, copy `chains/*.sh` to the root, restore, then continue with GRPO, then position reindexing, then TACO ([[strict-experiment-order]]). Never write tokens into files. See [[rga-indexer-project]].
