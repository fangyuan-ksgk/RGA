"""Extra benchmarks for eval_sparse.py (same decoding rules; only prompt + scorer differ). Fixed seed-0 shuffles.
  mmlupro: TIGER-Lab/MMLU-Pro test (12k, 14 subjects, up to 10 options); answer = the option letter in \\boxed{}.
  bbh:     lukaemon/bbh, all 27 tasks pooled (6.5k); answer in \\boxed{}, exact match after normalisation ("(A)" -> "a").
  lcb:     LiveCodeBench v6 lite (~1055 problems, see lcb.py); held out (phase-1 code traces use HumanEval/MBPP only).
  tacotest: TACO test split, filtered (taco_test.py, protocol/make_taco_test.py); same distribution as the TACO training prompts, same prompt as lcb.
  ifeval:  google/IFEval (541 prompts); correct = every instruction followed (prompt-level strict, lm-eval checker in ifeval_lib/),
           checked on the text after </think>.
  code:    HumanEval (164) + MBPP test (500) = 664 problems; the last ```python block after </think> must pass the unit tests
           (scorers.run_py: python -I in a temp dir, 15 s timeout)."""
import re, functools
from datasets import load_dataset, concatenate_datasets
from scorers import boxed, run_py

BBH = ['boolean_expressions', 'causal_judgement', 'date_understanding', 'disambiguation_qa', 'dyck_languages', 'formal_fallacies', 'geometric_shapes',
       'hyperbaton', 'logical_deduction_five_objects', 'logical_deduction_seven_objects', 'logical_deduction_three_objects', 'movie_recommendation',
       'multistep_arithmetic_two', 'navigate', 'object_counting', 'penguins_in_a_table', 'reasoning_about_colored_objects', 'ruin_names',
       'salient_translation_error_detection', 'snarks', 'sports_understanding', 'temporal_sequences', 'tracking_shuffled_objects_five_objects',
       'tracking_shuffled_objects_seven_objects', 'tracking_shuffled_objects_three_objects', 'web_of_lies', 'word_sorting']


@functools.lru_cache(None)
def load(name):
    if name == "mmlupro": return load_dataset("TIGER-Lab/MMLU-Pro", split="test").shuffle(seed=0)
    if name == "bbh":
        parts = [load_dataset("lukaemon/bbh", t, split="test").map(lambda e, t=t: dict(task=t)) for t in BBH]
        return concatenate_datasets(parts).shuffle(seed=0)
    if name == "lcb":
        import lcb; return lcb.load()
    if name == "tacotest":
        import taco_test; return taco_test.load()
    if name == "ifeval": return load_dataset("google/IFEval", split="train")
    if name == "code":
        he = [dict(src="he", text=e["prompt"], entry=e["entry_point"], test=e["test"], setup="", tests=[]) for e in load_dataset("openai/openai_humaneval", split="test")]
        mb = [dict(src="mbpp", text=e["text"], entry="", test="", setup=e["test_setup_code"], tests=e["test_list"]) for e in load_dataset("google-research-datasets/mbpp", "full")["test"]]
        import random; L = he + mb; random.Random(0).shuffle(L); return L


def prompt(name, e):
    if name == "mmlupro":
        opts = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(e["options"]))
        return f"{e['question']}\n\nOptions:\n{opts}\n\nPut the letter of the correct option in \\boxed{{}}."
    if name == "bbh": return e["input"] + "\nPut the final answer in \\boxed{}."
    if name in ("lcb", "tacotest"):
        import lcb; return lcb.prompt(e)
    if name == "ifeval": return e["prompt"]
    if name == "code":
        if e["src"] == "he":
            return f"Complete the following Python function. Give the full function (with imports) in one ```python block.\n\n```python\n{e['text']}```"
        return f"{e['text']}\nYour code must pass these tests:\n" + "\n".join(e["tests"]) + "\nGive the solution in one ```python block."


def _n(a):
    a = (a or "").strip().lower().replace("\\text{", "").replace("}", "").replace("{", "").rstrip(".").strip()
    return re.sub(r"^\((\w)\)$", r"\1", a)


def correct(name, e, out):
    if name == "mmlupro":
        b = boxed(out); m = re.search(r"[A-J]", b or ""); return bool(m) and m.group(0) == e["answer"]
    if name == "bbh": return _n(boxed(out)) == _n(e["target"])
    if name == "lcb":
        import lcb; blocks = re.findall(r"```(?:python|py|Python)?\n(.*?)```", out, re.S)
        return bool(blocks) and lcb.correct(e, blocks[-1])
    if name == "tacotest":
        import taco_test; blocks = re.findall(r"```(?:python|py|Python)?\n(.*?)```", out, re.S)
        return bool(blocks) and taco_test.correct(e, blocks[-1])
    if name == "ifeval":
        from ifeval_lib import utils as ifu
        return bool(ifu.process_results(e, [out.strip()])["prompt_level_strict_acc"])
    if name == "code":
        blocks = re.findall(r"```(?:python)?\n(.*?)```", out, re.S)
        if not blocks: return False
        code = blocks[-1]
        if e["src"] == "he":
            if f"def {e['entry']}" not in code: code = e["text"] + code
            return run_py(code + "\n\n" + e["test"] + f"\ncheck({e['entry']})\n")
        return run_py(e["setup"] + "\n" + code + "\n" + "\n".join(e["tests"]) + "\n")
