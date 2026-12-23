"""APIGen phase-2 training prompts (2026-12-12): apigen_data.train() (fixed seed-0 shuffle, items 1000+, minus queries duplicated
in the test split), rendered exactly as eval_sparse.py --dataset apigen renders test items (user query + tools, Qwen3 tool
template, thinking on). Writes gsm/apigentrain_prompts.json {i: chat-rendered prompt}, i = index into apigen_data.train().
  ~/venv35/bin/python protocol/make_apigen_prompts.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import apigen_data as A
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")   # Qwen3-4B and -8B share the chat template and tokenizer
out = {i: tok.apply_chat_template(A.messages(e), tools=A.tools(e), add_generation_prompt=True, enable_thinking=True, tokenize=False)
       for i, e in enumerate(A.train())}
json.dump(out, open("gsm/apigentrain_prompts.json", "w"))
print(f"{len(out)} APIGen training prompts")
