---
name: kill-by-pid-only
description: Never use pkill -f / kill $(pgrep -f pattern) — the pattern matches the invoking shell itself and kills it
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3f1d8c9b-b5ef-43c3-9476-f99d634abf40
  modified: 2026-11-06T08:55:38.085Z
---

Kill background jobs only by a PID looked up in a separate command (ps -eo pid,cmd | grep ... | grep -v grep), never `pkill -f X` or `kill $(pgrep -f X)` in the same command line.

**Why:** the pattern text appears in the invoking shell's own command line, so it kills the tool's shell (exit 144) and any later commands in that call silently don't run. Happened 3 times in the RGA indexer project (~/rga_evict).

**How to apply:** look up PIDs first, then `kill <pid>` in a new call; re-run any follow-up commands that were chained after the kill. `pgrep -f` inside a long-running chain script's wait loop is fine.
