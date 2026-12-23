---
name: server-migration-2026-12
description: Where everything lives after the 2026-12-23 server shutdown (GitHub repo RGA, releases) and what to do next
metadata:
  type: project
---
The old server went down around 2026-12-23. Code, slim results, memory and agy skill are in the private GitHub repo `fangyuan-ksgk/RGA`; `HANDOFF.md` there is the work list, `README.md` the setup and recipe. Checkpoints and training traces are assets of its releases `ckpt-v3` and `data-v3` (`env/restore.sh` downloads them).

**Why:** Hugging Face was the user's choice for checkpoints, but the account's private storage was full (403), and making them public was not approved.
**How to apply:** clone to `~/rga_evict`, copy `chains/*.sh` to the root, restore, then continue with GRPO, then position reindexing, then TACO ([[strict-experiment-order]]). Never write tokens into files. See [[rga-indexer-project]].
