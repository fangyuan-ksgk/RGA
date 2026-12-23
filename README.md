# RGA

Sparse-attention indexers for frozen Qwen3-4B / 8B. At every token and layer an indexer picks a few old keys; the model
attends only to those, a 64-token window and the first token.

**Principle: attention is not causation.** RGA trains the indexer on gate gradients (how much the loss changes if a key is
kept). DSA, the baseline, trains it on attention mass. Everything else is the same in both arms.

Headline metric: the fewest keys per layer that still match full attention's accuracy. All accuracy tables:
[`results/TABLES.txt`](results/TABLES.txt), produced by `analysis/compare_tables.py`. Report (Dec 7, older than the APIGen and
LiveCodeBench-16k results): `protocol/rga_plan.pdf`. **What to do next: [`HANDOFF.md`](HANDOFF.md).**

## Layout
| path | what |
|---|---|
| `rga2/model.py, sparse.py, ga_triton.py, kernels.py, topk_sort.py` | frozen model split per layer, masks, gated attention with gate gradients |
| `rga2/labels.py, indexer.py, train.py` | offline RGA / attention labels, the indexer, phase 1 and phase 2 training (`--dsa` = baseline) |
| `rga2/decode.py`, `eval_sparse.py` | batched sparse decoder (prefill is sparse too), accuracy evaluation |
| `rga2/grpo.py` | new, not yet validated: GRPO with a budget the indexer chooses |
| `rga2/lookthere.py, opshap.py` | two other causal targets, both lost to the RGA target (`--lt`) |
| `scorers.py, bench_extra.py, lcb.py, apigen_data.py, bfcl_data.py, taco_test.py, ifeval_lib/` | benchmarks and scoring |
| `gen_vllm.py`, `rga2/jsonl_to_traces.py`, `protocol/` | training data generation, report source |
| `chains/` | the exact command sequences that produced each result |
| `analysis/` | analysis scripts and their outputs |
| `results/study{4b,8b}/*.jsonl.gz` | per-item results, generated text removed; `logs/` training and evaluation logs |
| `memory/`, `skills/agy/` | Claude Code memory files and the agy (Gemini reviewer) skill |
| `reports/` | older PDFs |

`rga2/README.md` describes an older version of the code.

## Set up a new server
Scripts assume the repo is at `~/rga_evict` and the venvs at `~/venv35`, `~/venv_vllm`.
```bash
git clone https://github.com/fangyuan-ksgk/RGA ~/rga_evict && cd ~/rga_evict
cp chains/*.sh .                                   # chains are run from the repo root
# main env: Python 3.12, torch 2.8.0+cu128 and triton 3.4.0 came from the system image (--system-site-packages)
uv venv --system-site-packages ~/venv35 && uv pip install -p ~/venv35/bin/python -r env/venv35.txt
uv venv ~/venv_vllm && uv pip install -p ~/venv_vllm/bin/python -r env/venv_vllm.txt    # vllm 0.10.1.1, only for data generation
bash env/restore.sh                                # checkpoints and training traces from the GitHub release (needs GITHUB_TOKEN)
# Claude Code memory: the folder name is the working directory with / replaced by -
mkdir -p ~/.claude/projects/-home-$USER/memory ~/.claude/skills && cp memory/*.md ~/.claude/projects/-home-$USER/memory/ && cp -r skills/agy ~/.claude/skills/
```
Not saved, download again: Qwen/Qwen3-4B and 8B; `~/data/apigen/xlam_function_calling_60k.json` (Salesforce/xlam-function-calling-60k);
`~/data/lcb` (livecodebench/code_generation_lite); `~/data/taco` (BAAI/TACO); `~/tools/tectonic` for the PDF.
GPU used: `env/gpu.txt`.

## Recipe
1. Phase 1 data: `chain_p1gen4b.sh` (generation), `chain_p1label4b.sh` (labels); 8B: `chain_p1_8b.sh`. Labels were several GB and are not saved; regenerate them from the saved traces.
2. Phase 1 (one shared indexer) and the first phase 2: `chain_study4b.sh`, `chain_study8b.sh`.
3. Phase 2 (per layer, online). Final version = v3, window 64, K 8-16, 2000 steps:
```bash
python -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_L4k --onp_frac 1.0 \
  --max_len 4096 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --init ckpt_idx/study4b/p1_rga.pt --seed 0 --out OUT.pt
# DSA: --init ckpt_idx/study4b/p1_dsa.pt --dsa --dsa_topk 16
```
   `--labels` is never read when `--onp_frac 1.0`, but the directory must not be empty; three files are kept for that.
4. Evaluation (176 keys per layer):
```bash
KBIG_LAYERS=$(seq -s, 9 20) KBIG=256 python eval_sparse.py --model Qwen/Qwen3-4B --dataset gsm8k --items 0-999 --batch 64 \
  --maxn 4096 --ctx 4096 --W 64 --k 32 --rows full,RR0=ckpt_idx/study4b/rr_s0.pt,DD0=ckpt_idx/study4b/dd3_s0.pt --out OUT.jsonl
```
   Keys/layer = 1 + 64 + mean selected: k32/KBIG256 176, k32/192 153, k32/128 131, k16/128 120, k16/64 98, k8/16 76, k4 69.
   To reuse full attention's rows add `--full_from FILE` with a raw file (restored by `env/restore.sh`: `gsm/eval*_L4k*.jsonl`, `protocol/results/`). The slim `results/*.gz` files have no text.
5. `chain_v3.sh`, `chain_sweep_v3*.sh` (GSM8K, MATH), `chain_code3*.sh`, `chain_lcb16k.sh` (LiveCodeBench), `chain_apigen*.sh` (APIGen).
   Chains wait for markers in `gsm/chain.log`; that log is included, so finished steps count as done.

## Checkpoints
Public on Hugging Face: https://huggingface.co/Ksgk-fy/RGA (`study{4b,8b}/NAME.pt`). Same files in the GitHub release `ckpt-v3` of this repo (`study{4b,8b}__NAME.pt`):
| name | trained on | target |
|---|---|---|
| `p1_rga`, `p1_dsa` | phase 1 | RGA / attention |
| `rr_s0,1` / `dd3_s0,1` | GSM8K | RGA / DSA |
| `rra3_s0,1` / `dda3_s0,1` | APIGen | RGA / DSA |
| `rrc3_s0,1` / `ddc3_s0,1` | TACO code | RGA / DSA |
| `grpo_init_s0` (4B) | `rr_s0` wrapped as the GRPO starting point | |
