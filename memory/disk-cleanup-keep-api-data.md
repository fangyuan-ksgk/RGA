---
name: disk-cleanup-keep-api-data
description: Disk is 200GB container (RunPod counts all files incl. /tmp); never delete data produced by API model calls
metadata:
  type: feedback
---
When freeing disk: keep any data that required API model responses (expensive to regenerate). Downloads/caches are fair game once approved.
**Why:** user said "we want to keep whatever data that requires API model response" (2026-11-16). RunPod's 200GB limit counts everything in the container (du -xsh /), not just df's overlay number; /tmp held 31GB from another session.
**How to apply:** measure with `du -xsh /`; HF hub here uses a shared hub/blobs store, so delete only blobs referenced solely by the removed model. Qwen3.5 models were removed on 2026-11-16.
