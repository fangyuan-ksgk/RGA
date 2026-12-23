# Plan (v2, 2026-12-02, after agy's review): length-controlled RGA vs DSA comparison on LCB

**Problem.** On LiveCodeBench at 8192 tokens, accuracy is about (share that finishes thinking) × 93%. DSA thinks about 800 tokens shorter (agy-verified), so 8k-capped LCB mostly measures conciseness. The cap curve (analysis/cap_curve.py) shows DSA ahead of RGA at every cap from 3k to 8k, and every one of those caps is still cap-limited.

## Design 1 (cleanest, do first): shared thinking, sparse answer
Take full attention's own thinking from code2_lcb8k_A.jsonl. Cut unclosed thinking at L and append "\n</think>\n\n". Feed [prompt + shared thinking] through each sparse arm's own sparse step(), then let each arm decode only the answer (cap 1024). Thinking length and content are identical for every arm, so the conciseness effect is fully removed. What remains is a test of how well each indexer's kept keys support writing the answer from a long context. Limitation: it doesn't test sparse drift during the thinking itself.

## Design 2: end-to-end budget forcing
Every arm gets thinking budget L. If `</think>` hasn't appeared by generated token L, inject the forced string, then allow an answer of up to 1024 tokens. Natural finishes get the same answer cap.
- **It does NOT fully remove conciseness.** Forced shares differ: at L=4096, 4B full 72%, RGA 68%, DSA 65% (known from greedy prefixes). So always report three strata per pair: both natural, one natural and one forced, both forced. Both-forced is the cleanest equal-thinking comparison.
- **Key-selection pressure grows with larger L**, not smaller: the key budget covers a smaller share of the cache. (v1 of this plan had this backwards.)
- **Pilot first:** one batch of 32 items on full, comparing "\n</think>\n\n" with Qwen3's official early-stop string. Check: % of forced runs with a valid code block; forced accuracy, and drop the design if it's near 0; unforced items identical to code2_lcb8k_A.
- **Budgets:** L=4096 on 4B and 8B first (about 3.5 h and 4.5 h). Avoid L=6144 with ctx=8192: 44 prompts would truncate the forced answer. Use L=5120, or ctx=0 documented.

## Win bar (fixed in advance)
"RGA benefit" = RGA significantly above DSA (paired sign test p < 0.05) on both seeds in the both-forced stratum (design 2) or overall (design 1). "Gap closed" = no significant difference. Report both seeds separately, plus vs full.

## Code (needs agy review before any GPU run)
- **Design 1:** a teacher-forced prefix through the sparse step(), then free decoding of the answer.
- **Design 2:** hook in rga2/decode.py generate_sparse_prefill, the same mechanism as the prompt injection (overwrite self.cur), so the CUDA graph and step() are unchanged.
  - Per-row [B] state: seen_close, stopped, forced, force_pos, row_cap.
  - Exact off-by-one handling at g == L, and no injection after <|im_end|>.
  - maxn ≥ L + len(force) + ans_cap.
  - think_budget, ans_cap and force_str go into cfg and into the --full_from match check.
  - Record forced and think_tok per row.

## Order
After the step-4 re-run (A1) and step 5 (A2), by the strict-order rule, and only with the user's approval. GSM8K/MATH at 4096 (A1) finish naturally much more often and already give a cleaner RGA-vs-DSA signal.
