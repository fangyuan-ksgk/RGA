# Plan (draft, 2026-12-02): why RGA falls into repetition loops, and a fix

**Finding (agy-verified, 4B GSM8K, step 4 v2, budget A).** RGA's whole deficit vs full and vs DSA comes from unclosed outputs. On problems full attention finishes and RGA doesn't, 58–66% of the RGA outputs end in a verbatim paragraph loop. DSA: 3–12%. Full attention, on all its unclosed outputs: 37%. When both finish, RGA and DSA are tied, and RGA is slightly shorter.

**Hypothesis.** To stop repeating, the model must attend to its own earlier copy of the paragraph, which is exactly what attention-mass targets (DSA) reward. RGA's target ranks keys by how much removing them raises the KL on the training traces. Those traces are greedy full-attention outputs that rarely loop, so in training, the keys that let the model notice it is repeating have little measured value. Selection drift can then let a loop start and never catch it.

## Step 1: diagnosis (no training; GPU replay only, small)
For 50 RGA loop cases and 50 matched DSA non-loop cases on the same problems, replay the generation up to the loop onset, i.e. the first token of the second copy, and record:
- **(a)** whether RGA's selected keys at the onset include any token of the first copy, vs DSA's selection at the same position fed the same prefix;
- **(b)** the attention mass full attention puts on the first copy at that position, from a dense forward over the same prefix.

Prediction if the hypothesis holds: full attention puts high mass on the first copy, DSA keeps it, RGA doesn't. A CPU-only start, no GPU: loop onset position, distance back to the first copy, and whether the distance falls inside the window (W=16) or needs selected keys.

## Step 2: candidate fixes (one at a time, each a small flagged diff reviewed by agy)
1. **Mixed target:** RGA target = (1-λ)·RGA + λ·attention mass, λ = 0.1–0.2. Cheap, and DSA's target code already exists.
2. **Structural:** reserve a few slots per layer for the highest-attention-mass keys (a hybrid indexer). Costs budget.
3. **Data:** add on-policy sparse traces that contain loops to phase 2, so RGA's measured gradients see the keys that break loops. Most "RGA-native", most expensive.

## Evaluation (fixed in advance)
4B GSM8K at budget A, both seeds, vs full and vs DSA. Success = loop rate down to DSA's level, and accuracy not significantly below full on both seeds. Then MATH at A to check the RGA headline isn't lost.

## Order
After step 4 (A1) and step 5 (A2), with the user's approval. Step 1's CPU part can run now at no GPU cost.

## Update after agy's review and the CPU diagnostic (analysis/loop_period.py, output analysis/loop_period_out_v2.txt)
- **Loop counts** among unclosed outputs (agy's rule: strict, or ≥3 copies, or ≥250 verbatim chars):

  | Benchmark | Full | RGA | DSA |
  |---|---|---|---|
  | 4B GSM8K (v2) | 30/92 | 53/121, 54/119 (DR0: 45/117) | 8/104, 0/93 (RD0: 5/93) |
  | 4B LCB | 118/546 | 38, 45 | 10, 14 |
  | 8B LCB | 86/558 | 16, 15 | 8, 7 |
  | 4B MATH (v1) | 14 | 9, 9 | 2, 2 |

- **DSA suppresses loops far below full attention everywhere.** RGA is between full and DSA, and above full on GSM8K. So hypothesis A (the indexer missed the first copy) can't be the whole story. Add **hypothesis B**: sparse selection changes whether induction/copy circuits keep a loop going. Step 1 must include full-attention loop cases as a reference group.
- **GSM8K loop periods mostly exceed W=16** (median 76–109 tokens for RGA), so selected keys matter.
- **Fix ranking (agy):**
  1. Mixed LOSS (1-λ)·L_RGA + λ·L_DSA (mix losses, not targets; different scales).
  2. A reserved attention-mass slot needs a second indexer at inference; only if 1 fails.
  3. Training on looping traces may BACKFIRE, because full attention predicts loop continuation, so the gradient rewards loop-sustaining keys; it would only work from the pre-loop divergence point.
- **Evaluation:** add 8B as a held-out check so λ isn't tuned on 4B GSM8K alone.
