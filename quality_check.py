#!/usr/bin/env python3
"""Quick correctness check: 20 auto-graded questions, baseline versus optimized.

  python3 quality_check.py --optimized CONFIG
  python3 quality_check.py --track cpu --optimized-flags="..."

Fails if the optimized build gets 2 or more additional questions wrong.
This is only a quick check, not a quality benchmark. Standard library only.
Exit status: 0 pass, 1 fail, 2 incomplete.
"""
import argparse, datetime, json, re, shlex, sys, unicodedata

import run_bench as rb
import demo

QUESTIONS = rb.ROOT / "quality" / "questions.json"
OUT = rb.ROOT / "results" / "quality.jsonl"


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def same(a, b):
    """Strict JSON equality: true is not 1, strings ignore case and extra spaces."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, str):
        return isinstance(b, str) and norm(a) == norm(b)
    if isinstance(a, bool) or a is None:
        return a is b
    return isinstance(b, (int, float)) and not isinstance(b, bool) and a == b


def grade(q, output):
    if q["type"] == "contains":
        text = norm(output)
        return any(re.search(rf"(?<!\w){re.escape(norm(x))}(?!\w)", text) for x in q["answer"])
    if q["type"] == "number":  # the last number in the reply is the answer
        found = re.findall(r"-?\d+(?:[.,]\d+)*", output)
        if not found:
            return False
        last = found[-1]
        if re.fullmatch(r"-?\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*", last):
            last = re.sub(r"[.,]", "", last)  # thousands separators
        try:
            return float(last.replace(",", ".")) == q["answer"]
        except ValueError:
            return False
    if q["type"] == "json":
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", output.strip())
        try:
            return same(q["answer"], json.loads(text))
        except ValueError:
            return False
    raise ValueError(f"unknown question type: {q['type']}")


def check(label, name, cmd, questions, session):
    """Return {question id: passed}. Raises if not every question could be asked."""
    cmd = cmd + ["--cache-ram", "0"]
    watch = rb.SwapWatch()
    passed = {}
    print(f"\n=== {label}: {name} ===", flush=True)
    with rb.server(cmd, rb.ROOT / "results" / f"server-quality-{label}.log"):
        for q in questions:
            res = rb.chat(q["prompt"])
            state = watch.check()
            passed[q["id"]] = grade(q, res["output"])
            row = {"session": session, "label": label, "config": name, "command": shlex.join(cmd),
                   "question": q["id"], "passed": passed[q["id"]], **state,
                   "time": rb.now(), **res}
            OUT.parent.mkdir(parents=True, exist_ok=True)
            with OUT.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{q['id']:8} {'ok' if passed[q['id']] else 'WRONG'}", flush=True)
            if "excluded" in state:
                raise RuntimeError(f"stopped, {state['excluded']}")
    return passed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    demo.add_config_args(ap)
    a = ap.parse_args()
    configs = demo.resolve_configs(ap, a)
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    rb.handle_signals()
    rb.keep_awake()
    session = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    results = {}
    try:
        for label, name, cmd in configs:
            results[label] = check(label, name, cmd, questions, session)
    except demo.ERRORS as e:
        print(f"\nINCOMPLETE, no verdict: {e}", file=sys.stderr)
        sys.exit(2)
    base, opt = results["baseline"], results["optimized"]
    wrong_base = [k for k, ok in base.items() if not ok]
    wrong_opt = [k for k, ok in opt.items() if not ok]
    extra = len(wrong_opt) - len(wrong_base)
    print(f"\nbaseline : {len(questions) - len(wrong_base)}/{len(questions)} correct, wrong: {wrong_base}")
    print(f"optimized: {len(questions) - len(wrong_opt)}/{len(questions)} correct, wrong: {wrong_opt}")
    print(f"newly wrong in optimized: {[k for k in wrong_opt if base[k]]}")
    if extra >= 2:
        print(f"FAIL: {extra} additional wrong answers. Re-run with one optimization at a time to find the cause.")
    else:
        print("PASS (quick check only, not a quality benchmark).")
    sys.exit(1 if extra >= 2 else 0)


if __name__ == "__main__":
    main()
