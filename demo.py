#!/usr/bin/env python3
"""Run one prompt on the baseline, then on an optimized configuration, and compare.

  python3 demo.py "your prompt" --optimized gpu-mtp2
  python3 demo.py --prompt-file prompts/2_python.txt --track cpu --optimized cpu-t12
  python3 demo.py "your prompt" --optimized-flags="-b 2048 -ub 1024"

gpu-mtp2 and the other names above are only examples of the syntax. Choose the
optimized configuration from your own measurements; there is no default.
Only one server runs at a time. Standard library only.
"""
import argparse, http.client, shlex, sys
from pathlib import Path

import run_bench as rb

ERRORS = (OSError, RuntimeError, http.client.HTTPException, ValueError)


def add_config_args(ap):
    ap.add_argument("--track", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--optimized", metavar="CONFIG",
                    help="a configuration name from 'python3 run_bench.py --list'")
    ap.add_argument("--optimized-flags", metavar="FLAGS", default="",
                    help='llama-server flags added to --optimized (or to the baseline); '
                         'write as --optimized-flags="..."')


def resolve_configs(ap, a):
    """Return [(label, config name, command)] for the baseline and the optimized build."""
    base = f"{a.track}-baseline"
    if not a.optimized and not a.optimized_flags:
        ap.error("choose the optimized configuration with --optimized and/or --optimized-flags")
    try:
        cmd = rb.optimized_command(a.track, a.optimized, a.optimized_flags)
    except ValueError as e:
        ap.error(str(e))
    if cmd == rb.CONFIGS[base]:
        print("Warning: the optimized command is identical to the baseline.", file=sys.stderr)
    label = a.optimized or base
    if a.optimized_flags:
        label += " + " + a.optimized_flags
    return [("baseline", base, rb.CONFIGS[base]), ("optimized", label, cmd)]


def run_one(label, cmd, prompt, max_tokens, warmup):
    cmd = cmd + ["--cache-ram", "0"]
    watch = rb.SwapWatch()

    def check_swap():
        state = watch.check()
        if "excluded" in state:
            raise RuntimeError(f"stopped, {state['excluded']}; reduce -c or -ub")
        return state["swap_growth_mb"]

    print("Loading the model ...", flush=True)
    with rb.server(cmd, rb.ROOT / "results" / f"server-demo-{label}.log") as (proc, load_s):
        check_swap()
        if warmup:
            print("Warm-up request (discarded) ...", flush=True)
            # Not the measured prompt: ngram-mod would copy the warm-up reply and look far faster.
            rb.chat("Say OK.", max_tokens=4)
            check_swap()
        print(flush=True)
        res = rb.measure(proc.pid, prompt, max_tokens=max_tokens,
                         on_text=lambda piece: print(piece, end="", flush=True))
        print()
        rb.validate(res, cmd)
        res.update(load_s=load_s, swap_growth_mb=check_swap())
    return res


def table(results):
    def acceptance(r):
        t = r["timings"]
        return 100 * t["draft_n_accepted"] / t["draft_n"] if t.get("draft_n") else None

    def gib(key):
        return lambda r: r[key] / 2**30 if r[key] else None

    rows = [
        ("TTFT (s)", lambda r: r["ttft_s"]),
        ("Prompt processing (tok/s)", lambda r: r["timings"].get("prompt_per_second")),
        ("Generation (tok/s)", lambda r: r["timings"].get("predicted_per_second")),
        ("Total time (s)", lambda r: r["total_s"]),
        ("Model load time (s)", lambda r: r["load_s"]),
        ("Peak footprint (GiB)", gib("footprint_peak_bytes")),
        ("Peak RSS (GiB)", gib("rss_peak_bytes")),
        ("System wired memory (GiB)", gib("system_wired_peak_bytes")),
        ("Swap growth (MB)", lambda r: r["swap_growth_mb"]),
        ("MTP draft acceptance (%)", acceptance),
    ]
    print(f"\n{'':28}{'baseline':>12}{'optimized':>12}")
    for title, get in rows:
        cells = []
        for label in ("baseline", "optimized"):
            v = get(results[label]) if label in results else None
            cells.append("n/a" if v is None else f"{v:.2f}")
        print(f"{title:28}{cells[0]:>12}{cells[1]:>12}")
    print("\nFootprint leaves out clean mmap'd pages; RSS includes resident ones; wired is system-wide.")
    print("One run per configuration: an illustration, not a benchmark. Use run_bench.py for medians.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--prompt-file", type=Path)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--no-warmup", action="store_true")
    add_config_args(ap)
    a = ap.parse_args()
    if bool(a.prompt) == bool(a.prompt_file):
        ap.error("give a prompt or --prompt-file (exactly one)")
    prompt = a.prompt or a.prompt_file.read_text()
    configs = resolve_configs(ap, a)
    rb.handle_signals()
    rb.keep_awake()
    if not rb.on_ac():
        print("Warning: the charger is not plugged in.", file=sys.stderr)
    results, failed = {}, False
    for label, name, cmd in configs:
        print(f"\n=== {label}: {name} ===\n{shlex.join(cmd)}")
        try:
            results[label] = run_one(label, cmd, prompt, a.max_tokens, not a.no_warmup)
        except ERRORS as e:
            print(f"\n{label} FAILED: {e}", file=sys.stderr)
            failed = True
    if results:
        table(results)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
