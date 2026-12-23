---
name: causal-target-papers-tested
description: LookThere / OperatorSHAP / interaction test tried as RGA replacements on 4B APIGen (Dec 2026); RGA target kept
metadata:
  type: project
---

User picked 3 NeurIPS 2026 papers as "more advanced" ways to find causally important tokens. Outcome on 4B APIGen, seed 0 (finished 2026-12-22): RGA's gate-gradient target stays the phase-2 recipe.
- LookThere (`rga2/lookthere.py`): full 2000-step runs, worse than RGA and DSA on held-out KL (`analysis/lt_stage1b.txt`).
- OperatorSHAP (`rga2/opshap.py`, my shared-mask variant): stopped at 100-step pilots by a pre-set rule (`analysis/shap_pilot/`).
- Both have real signal in a one-step test (swapped-value control `--null`), but one-step success did not predict training success.

**Why:** avoids re-running these. **How to apply:** untested: many-sample LookThere starting from a finished RGA indexer. 8B APIGen (`chain_apigen_8b.sh`) was launched afterwards with the unchanged recipe. See [[attention-not-causation]], [[strict-experiment-order]].
