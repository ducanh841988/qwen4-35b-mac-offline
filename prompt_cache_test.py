#!/usr/bin/env python3
"""Experiment E: two questions about the same long text, with the prompt cache off and on.

  python3 prompt_cache_test.py                          # gpu-baseline
  python3 prompt_cache_test.py gpu-baseline cpu-baseline

The metric is the TTFT of the second question. Rows go to results/raw.jsonl.
The timings in each row show whether tokens were really reused. Standard library only.
"""
import argparse, datetime, shlex, statistics, sys, time

import run_bench as rb

TEXT = rb.ROOT / "prompts" / "3_summary_vi.txt"
QUESTIONS = {"q1": "Hợp tác xã trong văn bản có bao nhiêu hộ thành viên?",
             "q2": "Hợp tác xã gặp những khó khăn chính nào? Trả lời ngắn gọn."}


def prompts():
    # Drop the summary instruction (first paragraph). The long text must come first
    # and the question last, so that both requests share a prefix.
    report = TEXT.read_text(encoding="utf-8").split("\n\n", 1)[1].strip()
    return {k: f"{report}\n\nCâu hỏi: {q}" for k, q in QUESTIONS.items()}


def bench(name, runs, cache_ram, session):
    cmd = rb.CONFIGS[name] + ["--cache-ram", str(cache_ram)]
    base = {"session": session, "config": f"{name}-promptcache", "experiment": "E",
            "command": shlex.join(cmd)}
    ttft = {False: [], True: []}
    path = rb.log_file(session, f"{name}-promptcache")
    where = {}
    try:
        base.update(rb.power_state())
        watch = rb.SwapWatch()
        with rb.server(cmd, path) as (proc, load_s):
            for i in range(runs + 1):
                for cache in (False, True):
                    # An unrelated uncached request, so that q1 cannot reuse the previous pair.
                    where = {"prompt": "flush", "run": i}
                    rb.chat("Say OK.", max_tokens=4)
                    for q, prompt in prompts().items():
                        where = {"prompt": f"E_cache_{'on' if cache else 'off'}_{q}", "run": i,
                                 "warmup": i == 0, "cache_prompt": cache}
                        res = rb.measure(proc.pid, prompt, cache=cache)
                        state = watch.check()
                        rb.validate(res, cmd, cache)
                        rb.record({**base, **where, "load_s": load_s, "time": rb.now(), **state, **res})
                        if "excluded" in state:
                            raise RuntimeError(f"stopped, {state['excluded']}")
                        t = res["timings"]
                        print(f"{name} cache {'on ' if cache else 'off'} {q} run {i}: ttft {res['ttft_s']:.3f} s, "
                              f"prompt tokens processed {t.get('prompt_n')}, reused {t.get('cache_n')}", flush=True)
                        if q == "q2" and i:
                            ttft[cache].append(res["ttft_s"])
    except Exception as e:
        rb.record({**base, **where, "time": rb.now(), "error": f"{type(e).__name__}: {e}",
                   "log_tail": rb.log_tail(path)})
        print(f"{name}: FAILED: {e}", file=sys.stderr)
        return False
    for cache, values in ttft.items():
        if values:
            print(f"{name} q2 TTFT, cache {'on ' if cache else 'off'}: median {statistics.median(values):.3f} s "
                  f"[{min(values):.3f}-{max(values):.3f}], {len(values)} runs")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*", metavar="CONFIG")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--rest", type=int, default=60)
    ap.add_argument("--cache-ram", type=int, default=0, help="llama-server --cache-ram in MiB")
    ap.add_argument("--allow-battery", action="store_true")
    a = ap.parse_args()
    names = a.configs or ["gpu-baseline"]
    unknown = [n for n in names if n not in rb.CONFIGS]
    if unknown:
        ap.error(f"unknown configuration: {unknown}; see python3 run_bench.py --list")
    if not rb.on_ac() and not a.allow_battery:
        sys.exit("Charger not plugged in. Plug in, or pass --allow-battery for a trial run.")
    rb.handle_signals()
    rb.keep_awake()
    session = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    ok = True
    for n, name in enumerate(names):
        if n:
            time.sleep(a.rest)
        ok = bench(name, a.runs, a.cache_ram, session) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
