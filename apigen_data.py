"""APIGen (Salesforce/xlam-function-calling-60k) single-turn function calling, for the RGA-vs-DSA pipeline (user 2026-12-03).
Field formats checked on the real file 2026-12-12 (agy-reviewed): id, query, answers = JSON string [{name, arguments}],
tools = JSON string [{name, description, parameters: {p: {type, description, default?}}}].
Split: fixed shuffle (seed 0); items 0-999 = test (eval); train = the rest minus any item whose lowercased query also occurs
in test (agy: 103 such duplicates).
Prompt: Qwen3 chat template with tools (JSON schema: xlam types -> JSON types; required = params whose type is not marked
"optional"; checked on the real file 2026-12-12: 'default' is present on most required params too, as an example value); the model answers with <tool_call>{"name", "arguments"}</tool_call> blocks after </think>.
Correct: bfcl_data's AST-style check (multiset of calls, any order). Gold arguments must match (strings case/space-insensitive,
numbers |a-b|<1e-9); optional parameters absent from the gold may be omitted or given their default value."""
import json, os, random, re
import bfcl_data

PATH = os.path.expanduser("~/data/apigen/xlam_function_calling_60k.json")
_POOL = None
_TYPES = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number", "number": "number",
          "bool": "boolean", "boolean": "boolean", "list": "array", "dict": "object", "set": "array", "tuple": "array", "any": "string"}


def pool():
    global _POOL
    if _POOL is None:
        d = json.load(open(PATH)); random.Random(0).shuffle(d); _POOL = d
    return _POOL


def test():
    return pool()[:1000]


def train():
    seen = {e["query"].strip().lower() for e in test()}
    return [e for e in pool()[1000:] if e["query"].strip().lower() not in seen]


def _jtype(t):
    base = re.split(r"[\[,]", str(t).strip())[0].strip().lower()
    return _TYPES.get(base, "string")


def _optional(spec):
    return "optional" in str(spec.get("type", "")).lower() or "default" in spec


def tools(e):
    out = []
    for f in json.loads(e["tools"]):
        props, req = {}, []
        for p, spec in (f.get("parameters") or {}).items():
            props[p] = {"type": _jtype(spec.get("type", "str")), "description": spec.get("description", "")}
            if "optional" not in str(spec.get("type", "")).lower(): req.append(p)   # real data: 'default' also on required params (example values)
        out.append({"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                                     "parameters": {"type": "object", "properties": props, "required": req}}})
    return out


def gold(e):
    """-> bfcl_data ground-truth format [{name: {arg: [allowed values]}}]."""
    specs = {f["name"]: (f.get("parameters") or {}) for f in json.loads(e["tools"])}
    gt = []
    for c in json.loads(e["answers"]):
        allowed = {k: [v] for k, v in (c.get("arguments") or {}).items()}
        for p, spec in specs.get(c["name"], {}).items():
            if p not in allowed and _optional(spec): allowed[p] = ["", spec["default"]] if "default" in spec else [""]
        gt.append({c["name"]: allowed})
    return gt


def messages(e):
    return [{"role": "user", "content": e["query"]}]


def correct(text_after_think, e):
    return bfcl_data.correct(text_after_think, gold(e))
