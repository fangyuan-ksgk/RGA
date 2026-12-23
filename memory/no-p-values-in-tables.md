---
name: no-p-values-in-tables
description: User finds "p vs full attention" useless; result tables show accuracy and gap, no p-values
metadata:
  type: feedback
---

Do not put p-values (or a pass/fail column based on them) in result tables for the user. Show accuracy and the gap to full attention.

**Why:** 2026-12-23, after an explanation of "p vs full attention", the user said "useless, drop it and represent the table".
**How to apply:** chat tables and the PDF report. Still avoid claiming a win from noise ([[no-small-sample-reports]]); say in words when a gap is too small to call. Related: [[headline-metric-min-k]].
