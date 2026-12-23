# Handoff, 2026-12-23

Order set by the user: GRPO first, then position reindexing, then the TACO test. Finish each step before the next; 4B before 8B.

## 1. GRPO with a budget the indexer chooses (4B, GSM8K) - code written, not validated
`python -m rga2.grpo init|train`; the docstring of `rga2/grpo.py` gives the method.
- State: a 2-step smoke run was finite (about 105 s/step at 4 questions x 4 samples, 18.9 GB). No pilot has been run.
- Fixed on 2026-12-23: `decode.py::_cut_mask` recorded the offered keys after they were overwritten; it now clones them.
- To do: agy review of that fix; check that `grpo_init_s0` scores like the fixed-K `rr_s0`; then pilots at `--target 10.8`:
  A plain, B `--null` (shuffled advantages, control), C `--rga` (plus the RGA loss); then 1000-item evaluations against fixed-K RR.
- Evaluate these checkpoints with `DYN_PRICE=1 DYN_CAP=64`; without it the learned cut-off is silently ignored.

## 2. Native position reindexing (4B, from scratch: phase 1 and phase 2) - nothing implemented
Paper: arXiv 2611.37952. User's instruction: do not recompute the KV cache. Store keys un-rotated and, inside the chosen subset,
only rotate each layer's key vectors.
- Distance from query i to kept key j = number of kept keys j' with j < j' <= i; score = q_i . R(-distance) k_j / sqrt(D).
- With our window of 64, distances inside the window do not change. A selected key gets 64 + number of later selected keys. The first token gets n - 1.
- Gate gradients also need a distance for keys that are not kept: use the one the key would get if inserted.
- Needed: a flag stored in the checkpoint, a gated-attention kernel with a cos/sin table by distance and its backward, un-rotated keys in the decoder. Dense layers and the teacher keep normal positions.
- Tests: everything kept equals ordinary attention; numeric gradient check; decoder equals teacher-forced forward. Then agy review and a smoke run.
- Compare with the existing RR at the same keys per layer on GSM8K.

## 3. TACO test (4B, then 8B) - scorer ready, no evaluation yet
`taco_test.py`, `chains/chain_tacotest.sh`, items in `gsm/tacotest_items.json` (386 of 1000 kept: 528 could not be graded, 83 copies of training problems, 3 duplicates).
- To fix first: the ">= 500 items" threshold in the chain; add `tacotest` to `analysis/compare_tables.py` and relax its 1000-item assert. Then a GPU smoke test.

## 4. APIGen on 8B - finished
All five key budgets are in `results/TABLES.txt`; indexer error is in `analysis/indexer_error_8b_apigen_trained_summary.txt`. Only the agy review of these results is missing.

## 5. Report
`protocol/make_plan.py` + `plan_results.json`: add APIGen, LiveCodeBench at 16k tokens, corrected v3 tables, the LookThere and
OperatorSHAP findings, and the stop-token bug (`*_eot` files are the corrected scores; use them where they exist). No p-values in tables.

## Not decided by the user yet
Smaller budgets on LiveCodeBench; SAS baseline; offline swap test; LaProx-label control.
