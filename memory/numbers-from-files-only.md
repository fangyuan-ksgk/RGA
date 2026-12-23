---
name: numbers-from-files-only
description: Never retype result numbers; paste them programmatically from the result files into messages to agy or the user
metadata:
  node_type: memory
  type: feedback
  originSessionId: 99199e9f-ceb3-4aa3-8dc2-9ba9c9469a63
  modified: 2026-12-03T05:02:11.364Z
---

When reporting results to agy or the user, put the numbers into the message by command substitution or by copying exact file output, never by retyping from memory.

**Why:** On 2026-12-03 I printed the correct LCB indexer-error summary, then sent agy a message with different, wrong KL and recall numbers (e.g. "attn 0.1082" where the file said 0.0847). agy caught it. The user already suspects sabotage, so a wrong number undermines every other number.

**How to apply:** Build agy prompts as `ask.sh "...$(grep ... summary.txt)..."`, or attach the file path and ask agy to read it. In replies to the user, quote only numbers agy has verified, copied from agy's reply or the file. Related: [[agy-supervisor]], [[no-small-sample-reports]].
