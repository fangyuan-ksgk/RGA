---
name: keep-gpu-busy
description: Never let the GPU go idle in the RGA project — always queue the next experiment chain before the current one ends
metadata:
  type: feedback
---
User (2026-11-18): "don't make the GPU go idling?" after I relaunched only the killed jobs and stopped.

**Why:** GPU time is the bottleneck; idle hours are wasted.

**How to apply:** whenever a chain is running, have the next chain queued (wait-on-DONE-marker pattern in gsm/chain.log) and a background watcher that wakes me on completion so I can queue more. See [[rga-indexer-project]].

Marker gotcha (2026-11-18): DONE markers in gsm/chain.log are matched by substring — `grep -q MATHMINK_DONE` matched an old `4BMATHMINK_DONE`, so a queued 8B eval started at once beside a running eval and OOMed. Always use `grep -qx` (whole line) and fresh marker names. Watch with the Monitor tool (tail -F chain.log + eval logs | grep --line-buffered '_DONE|Traceback|Error|OutOfMemory|vs full'), re-arm every 30 min. Queue the next chain right away so the GPU never depends on the watcher.
