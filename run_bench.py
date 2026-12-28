#!/usr/bin/env python3
"""Benchmark llama.cpp on CPU only and on the Metal GPU. Standard library only.

  python3 run_bench.py                                    # all configurations
  python3 run_bench.py gpu-baseline gpu-mtp2              # selected ones
  python3 run_bench.py --list

Continue one session over several invocations, re-checking the baseline only at the end:
  python3 run_bench.py gpu-baseline gpu-mtp1 --session s1 --no-end-baseline
  python3 run_bench.py gpu-ub1024 --session s1

Define and measure a combined configuration (<FLAGS> and <CONFIG> come from your measurements):
  python3 run_bench.py gpu-baseline --gpu-optimized <CONFIG> --gpu-optimized-flags="<FLAGS>"

Exit status: 0 ok, 1 a configuration failed or is incomplete, 3 baseline drift over 5%.
"""
import argparse, contextlib, datetime, json, os, re, shlex, shutil, signal, socket, statistics
import subprocess, sys, threading, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results" / "raw.jsonl"
URL = "http://127.0.0.1:8080"
MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"
SWAP_LIMIT_MB = 256
DRIFT_LIMIT = 0.05

COMMON = ["llama-server", "-hf", MODEL, "--offline", "--no-mmproj", "-c", "8192",
          "--parallel", "1", "--jinja", "--reasoning", "off", "--load-mode", "mmap",
          "--host", "127.0.0.1", "--port", "8080"]
GPU = ["-ngl", "all"]
CPU = ["--device", "none", "-ngl", "0"]
NGRAM = ["--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
NGRAM_RAM = ["--lazy-mode", "off", "-ot", "per_layer_token_embd=CPU"]

def gpu(*extra, ngram=NGRAM):
    return COMMON + GPU + ngram + list(extra)

def cpu(*extra, ngram=NGRAM):
    return COMMON + CPU + ngram + list(extra)

def mtp(n):
    return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]

FLAG = re.compile(r"--?[A-Za-z]")

def override(cmd, extra):
    """Append extra flags to cmd, first removing earlier uses of the same flag spelling."""
    names = {t for t in extra if FLAG.match(t)}
    out, dropping = [], False
    for token in cmd:
        if token in names:
            dropping = True
        elif dropping and not FLAG.match(token):
            dropping = False
        else:
            dropping = False
            out.append(token)
    return out + extra

def experiments(track, build):
    """Experiments A to D of the spec, one changed factor each."""
    return {
        f"{track}-baseline": build(),
        **{f"{track}-mtp{n}": build(*mtp(n)) for n in (1, 2, 3)},
        f"{track}-ngram-ram": build(ngram=NGRAM_RAM),
        **{f"{track}-ub{n}": build("-b", "2048", "-ub", str(n)) for n in (512, 1024, 2048)},
        f"{track}-fa-on": build("-fa", "on"),
        f"{track}-fa-off": build("-fa", "off"),
        f"{track}-kv-q8": build("-ctk", "q8_0", "-ctv", "q8_0"),
    }

CONFIGS = {
    **experiments("gpu", gpu),
    **experiments("cpu", cpu),
    "cpu-t8": cpu("-t", "8"),
    "cpu-t12": cpu("-t", "12"),
    "cpu-t16": cpu("-t", "16"),
}

# Follow-up GPU experiments (no download needed): one change each on top of MTP 2 + ubatch 2048.
_UB = ["-b", "2048", "-ub", "2048"]
CONFIGS.update({
    "gpu-mtp2-ub2048": gpu(*mtp(2), *_UB),
    "gpu-mtp3-ub2048": gpu(*mtp(3), *_UB),
    "gpu-mtp2-ub2048-ngram": override(gpu(*mtp(2), *_UB), ["--spec-type", "draft-mtp,ngram-mod"]),
    "gpu-mtp2-ub2048-fa-off": gpu(*mtp(2), *_UB, "-fa", "off"),
    "gpu-mtp2-ub2048-pmin75": gpu(*mtp(2), *_UB, "--spec-draft-p-min", "0.75"),
})

def optimized_command(track, name, flags):
    """Command for a combined configuration. Raises ValueError on a bad definition."""
    name = name or f"{track}-baseline"
    extra = shlex.split(flags or "")
    if name not in CONFIGS or not name.startswith(track + "-"):
        valid = ", ".join(n for n in CONFIGS if n.startswith(track + "-"))
        raise ValueError(f"the {track} optimized configuration must be based on one of: {valid}")
    if {"--host", "--port", "-hf", "-m", "--model"} & set(extra):
        raise ValueError("optimized flags cannot change the host, port or model")
    return override(CONFIGS[name], extra)

def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout

def swap_mb():
    return float(re.search(r"used = ([\d.]+)M", sh(["sysctl", "vm.swapusage"])).group(1))

def vm_stat():
    """(page size, {counter name: pages}) from vm_stat."""
    text = sh(["vm_stat"])
    size = int(re.search(r"page size of (\d+) bytes", text).group(1))
    return size, {k: int(v) for k, v in re.findall(r'^"?([^:"\n]+)"?:\s+(\d+)\.', text, re.M)}

def mem_pressure():
    """macOS memory pressure level: 1 normal, 2 warning, 4 critical."""
    out = sh(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip()
    return int(out) if out.isdigit() else None

class SwapWatch:
    """Swap growth and swapouts since the start of a configuration."""
    def __init__(self):
        self.used = swap_mb()
        self.swapouts = vm_stat()[1]["Swapouts"]
        self.start = {"start_swap_used_mb": self.used, "start_mem_pressure": mem_pressure()}

    def check(self):
        size, pages = vm_stat()
        grown = swap_mb() - self.used
        out = pages["Swapouts"] - self.swapouts
        state = {**self.start, "swap_growth_mb": grown, "swapouts_delta_pages": out,
                 "mem_pressure": mem_pressure()}
        out_mb = out * size / 2**20
        if max(grown, out_mb) > SWAP_LIMIT_MB:
            state["excluded"] = f"swapping: swap used grew {grown:.0f} MB, swapped out {out_mb:.0f} MB"
        return state

def on_ac():
    return "AC Power" in sh(["pmset", "-g", "batt"])

def power_state():
    batt = sh(["pmset", "-g", "batt"])
    percent = re.search(r"(\d+)%", batt)
    mode = re.search(r"^\s*(lowpowermode|powermode)\s+(\d+)", sh(["pmset", "-g"]), re.M)
    return {"on_ac": "AC Power" in batt,
            "power_source": "AC" if "AC Power" in batt else "battery",
            "battery_percent": int(percent.group(1)) if percent else None,
            "pmset_mode": f"{mode.group(1)} {mode.group(2)}" if mode else None,
            "low_power_mode": mode.group(2) == "1" if mode else None}

def peak_bytes(pid):
    """Lifetime peak phys_footprint. It leaves out clean file-backed (mmap) pages."""
    m = re.search(r"phys_footprint_peak:\s*(\d+) B", sh(["footprint", "-f", "bytes", str(pid)]))
    return int(m.group(1)) if m else None

def rss_bytes(pid):
    out = sh(["ps", "-o", "rss=", "-p", str(pid)]).strip()
    return int(out) * 1024 if out.isdigit() else None

def wired_bytes():
    """Wired memory of the whole system, not only of the server."""
    size, pages = vm_stat()
    return pages["Pages wired down"] * size

def handle_signals():
    """Turn SIGTERM and SIGHUP into SystemExit, so that 'finally' blocks stop the server."""
    def leave(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) != signal.SIG_IGN:
            signal.signal(sig, leave)

def keep_awake():
    """Prevent sleep for as long as this process lives."""
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])

def port_in_use():
    url = urllib.parse.urlparse(URL)
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex((url.hostname, url.port)) == 0

def start(cmd, log_path):
    if port_in_use():
        raise RuntimeError(f"port of {URL} already answers; stop the other server first")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        while time.perf_counter() - t0 < 900:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited, see {log_path}")
            try:
                with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                    if r.status == 200:
                        load_s = time.perf_counter() - t0
                        if proc.poll() is not None:
                            raise RuntimeError(f"server exited after /health answered, see {log_path}")
                        return proc, load_s
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("server did not become ready in 900 s")
    except BaseException:
        stop(proc)
        raise

def stop(proc):
    proc.terminate()
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()

@contextlib.contextmanager
def server(cmd, log_path):
    """Start one llama-server, yield (process, load seconds), always stop it."""
    proc, load_s = start(cmd, log_path)
    try:
        yield proc, load_s
    finally:
        stop(proc)

def log_tail(path, size=2000):
    try:
        return Path(path).read_text(errors="replace")[-size:]
    except OSError:
        return ""

def chat(prompt, cache=False, on_text=None, max_tokens=256):
    """Stream one reply. Raises if the stream has no text or no final timings."""
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42,
            "max_tokens": max_tokens, "stream": True, "cache_prompt": cache}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0, ttft, text, reasoning, timings = time.perf_counter(), None, [], [], {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            delta = chunk["choices"][0]["delta"] if chunk.get("choices") else {}
            piece, thought = delta.get("content"), delta.get("reasoning_content")
            if (piece or thought) and ttft is None:
                ttft = time.perf_counter() - t0
            if thought:
                reasoning.append(thought)
            if piece:
                text.append(piece)
                if on_text:
                    on_text(piece)
            timings = chunk.get("timings", timings)
    if ttft is None:
        raise RuntimeError("the stream ended without any output")
    if any(timings.get(k) is None for k in ("prompt_per_second", "predicted_per_second")):
        raise RuntimeError("the stream ended without final timings")
    res = {"ttft_s": ttft, "total_s": time.perf_counter() - t0, "timings": timings, "output": "".join(text)}
    if reasoning:
        res["reasoning"] = "".join(reasoning)
    return res

def measure(pid, prompt, **kwargs):
    """chat() plus memory figures. RSS and wired memory are sampled during the request."""
    samples = {"rss": [], "wired": []}
    done = threading.Event()

    def sample():
        for key, value in (("rss", rss_bytes(pid)), ("wired", wired_bytes())):
            if value is not None:
                samples[key].append(value)

    def loop():
        while not done.wait(0.5):
            sample()

    sample()
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        res = chat(prompt, **kwargs)
        sample()
    finally:
        done.set()
        thread.join()
    res.update(footprint_peak_bytes=peak_bytes(pid),                  # process, lifetime peak
               rss_peak_bytes=max(samples["rss"], default=None),      # process, max during request
               system_wired_peak_bytes=max(samples["wired"], default=None))  # whole system
    return res

def validate(res, cmd, cache=False):
    """Raise if a measured run does not show what its configuration claims."""
    t = res["timings"]
    if any("draft-mtp" in c for c in cmd) and not t.get("draft_n"):
        raise RuntimeError("MTP is configured but the timings have no draft_n")
    if not cache and t.get("cache_n", 0) != 0:
        raise RuntimeError(f"prompt cache is off but cache_n = {t['cache_n']}")

def record(row):
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with RAW.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def now():
    return datetime.datetime.now().isoformat(timespec="seconds")

def log_file(session, label):
    return ROOT / "results" / f"server-{session}-{label}.log"

def discarded_load(name, session):
    """Load the model once and throw the time away, so later loads are comparable."""
    cmd = CONFIGS[name] + ["--cache-ram", "0"]
    path = log_file(session, "discarded-load")
    row = {"session": session, "config": "discarded-load", "command": shlex.join(cmd), "time": now()}
    try:
        with server(cmd, path) as (_, load_s):
            record({**row, "discarded_load_s": load_s})
    except Exception as e:
        record({**row, "error": f"{type(e).__name__}: {e}", "log_tail": log_tail(path)})
        print(f"discarded load FAILED: {e}")

def bench(name, runs, session, pass_id=None, label=None):
    """Measure one configuration. Returns True only if every run succeeded."""
    label = label or name
    cmd = CONFIGS[name] + ["--cache-ram", "0"]
    path = log_file(session, label)
    base = {"session": session, "pass": pass_id or session, "config": label, "command": shlex.join(cmd)}
    where = {}
    try:
        prompts = {p.stem: p.read_text() for p in sorted((ROOT / "prompts").glob("*.txt"))}
        if not prompts:
            raise RuntimeError(f"no prompts in {ROOT / 'prompts'}")
        base.update(expected_rows=len(prompts) * runs, **power_state())
        watch = SwapWatch()
        with server(cmd, path) as (proc, load_s):
            for pname, prompt in prompts.items():
                for i in range(runs + 1):
                    where = {"prompt": pname, "run": i, "warmup": i == 0}
                    res = measure(proc.pid, prompt)
                    state = watch.check()
                    validate(res, cmd)
                    record({**base, **where, "load_s": load_s, "after_discarded_load": True,
                            "time": now(), **state, **res})
                    if "excluded" in state:
                        raise RuntimeError(f"stopped, {state['excluded']}")
                    t = res["timings"]
                    print(f"{label} {pname} run {i}: ttft {res['ttft_s']:.3f} s, "
                          f"prompt {t['prompt_per_second']:.2f} t/s, gen {t['predicted_per_second']:.2f} t/s",
                          flush=True)
    except Exception as e:
        record({**base, **where, "time": now(), "error": f"{type(e).__name__}: {e}",
                "log_tail": log_tail(path)})
        print(f"{label}: FAILED: {e}")
        return False
    return True

def load_rows(session):
    """Rows of a session, keeping only the latest pass of each configuration label."""
    rows = []
    if RAW.exists():
        for line in RAW.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("session") == session and "experiment" not in row and row.get("config") != "discarded-load":
                rows.append(row)
    latest = {r["config"]: r.get("pass", "") for r in rows}
    return [r for r in rows if r.get("pass", "") == latest[r["config"]]]

def measured(rows):
    return [r for r in rows if "timings" in r and not r.get("warmup") and "excluded" not in r
            and "error" not in r]

def median_of(rows, metric):
    get = (lambda r: r.get(metric)) if metric in ("ttft_s", "total_s") else (lambda r: r["timings"].get(metric))
    values = [get(r) for r in rows if get(r) is not None]
    return statistics.median(values) if values else None

def summary(session):
    rows = load_rows(session)
    good = measured(rows)

    def fmt(values):
        values = [v for v in values if v is not None]
        if not values:
            return "n/a"
        return f"{statistics.median(values):.2f} [{min(values):.2f}-{max(values):.2f}]"

    def gib(values):
        values = [v for v in values if v is not None]
        return f"{max(values) / 2**30:.2f} GiB" if values else "n/a"

    print(f"\nSession {session}: median [min-max] of measured runs")
    failed = []
    for config in dict.fromkeys(r["config"] for r in rows):
        mine = [r for r in rows if r["config"] == config]
        ok = [r for r in good if r["config"] == config]
        expected = max((r.get("expected_rows", 0) for r in mine), default=0)
        errors = [r["error"] for r in mine if "error" in r] + [r["excluded"] for r in mine if "excluded" in r]
        if errors or len(ok) < expected:
            failed.append(f"{config}: {len(ok)}/{expected or '?'} measured runs"
                          + (f"; {errors[-1]}" if errors else ""))
        if not ok:
            continue
        drafted = sum(r["timings"].get("draft_n") or 0 for r in ok)
        accepted = sum(r["timings"].get("draft_n_accepted") or 0 for r in ok)
        print(f"\n{config}: load {fmt([r.get('load_s') for r in ok])} s | "
              f"peak footprint {gib([r.get('footprint_peak_bytes') for r in ok])} | "
              f"peak RSS {gib([r.get('rss_peak_bytes') for r in ok])} | "
              f"system wired {gib([r.get('system_wired_peak_bytes') for r in ok])} | "
              f"max swap growth {max(r.get('swap_growth_mb', 0) for r in mine):.0f} MB | "
              f"MTP acceptance {f'{100 * accepted / drafted:.1f}%' if drafted else 'n/a'}")
        for prompt in dict.fromkeys(r["prompt"] for r in ok):
            g = [r for r in ok if r["prompt"] == prompt]
            print(f"  {prompt:14} n={len(g)} | ttft {fmt([r['ttft_s'] for r in g])} s | "
                  f"prompt {fmt([r['timings'].get('prompt_per_second') for r in g])} t/s | "
                  f"gen {fmt([r['timings'].get('predicted_per_second') for r in g])} t/s | "
                  f"total {fmt([r['total_s'] for r in g])} s")
    if failed:
        print("\nFAILED or PARTIAL configurations:\n  " + "\n  ".join(failed))

def drift(session, track):
    """Compare the first and the end-of-session baseline. True, False, or None if not comparable."""
    rows = measured(load_rows(session))
    first = [r for r in rows if r["config"] == f"{track}-baseline"]
    last = [r for r in rows if r["config"] == f"{track}-baseline-end"]
    flagged, compared = [], 0
    for prompt in dict.fromkeys(r["prompt"] for r in first):
        for metric in ("ttft_s", "prompt_per_second", "predicted_per_second"):
            a = median_of([r for r in first if r["prompt"] == prompt], metric)
            b = median_of([r for r in last if r["prompt"] == prompt], metric)
            if a and b is not None:
                compared += 1
                if abs(b - a) / a > DRIFT_LIMIT:
                    flagged.append(f"{prompt} {metric}: {a:.3f} -> {b:.3f} ({100 * (b - a) / a:+.1f}%)")
    if not compared:
        print(f"\n{track}: baseline drift could not be checked")
        return None
    if flagged:
        print(f"\nWARNING, {track} baseline drifted more than {DRIFT_LIMIT:.0%}; measure again:\n  "
              + "\n  ".join(flagged))
        return True
    print(f"\n{track} baseline: start and end medians are within {DRIFT_LIMIT:.0%}")
    return False

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--rest", type=int, default=60)
    ap.add_argument("--session", help="name of a new or earlier session to add to")
    ap.add_argument("--no-end-baseline", action="store_true")
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--list", action="store_true")
    for track in ("gpu", "cpu"):
        ap.add_argument(f"--{track}-optimized", metavar="CONFIG", help=f"defines {track}-optimized")
        ap.add_argument(f"--{track}-optimized-flags", metavar="FLAGS",
                        help=f'defines {track}-optimized; write as --{track}-optimized-flags="..."')
    a = ap.parse_args()
    defined = []
    for track in ("gpu", "cpu"):
        name, flags = getattr(a, f"{track}_optimized"), getattr(a, f"{track}_optimized_flags")
        if name or flags:
            try:
                CONFIGS[f"{track}-optimized"] = optimized_command(track, name, flags)
            except ValueError as e:
                ap.error(str(e))
            defined.append(f"{track}-optimized")
    if a.list:
        print("\n".join(f"{n}: {shlex.join(c)}" for n, c in CONFIGS.items()))
        return 0
    unknown = [n for n in a.configs if n not in CONFIGS]
    if unknown:
        ap.error(f"unknown configuration: {', '.join(unknown)}; see --list")
    if a.runs < 1:
        ap.error("--runs must be at least 1")
    if a.session and not re.fullmatch(r"[\w.-]+", a.session):
        ap.error("--session may only contain letters, digits, '.', '_' and '-'")
    if not on_ac() and not a.allow_battery:
        sys.exit("Charger not plugged in. Plug in, or pass --allow-battery for a trial run.")
    if port_in_use():
        sys.exit(f"The port of {URL} already answers. Stop the other server first.")
    handle_signals()
    keep_awake()
    stamp = datetime.datetime.now()
    session = a.session or stamp.strftime("%Y%m%d-%H%M%S")
    pass_id = stamp.strftime("%Y%m%d-%H%M%S-%f")
    names = list(dict.fromkeys(a.configs + defined if a.configs else CONFIGS))
    print(f"Session {session}")
    discarded_load(names[0], session)
    ok, drifted = True, False
    for name in names:
        time.sleep(a.rest)
        ok = bench(name, a.runs, session, pass_id) and ok
    if not a.no_end_baseline:
        for track in ("gpu", "cpu"):
            done = {r["config"] for r in load_rows(session)}
            others = {c for c in done if c.startswith(track + "-")} - {f"{track}-baseline", f"{track}-baseline-end"}
            if f"{track}-baseline" not in done:
                if others:
                    print(f"\n{track}: no baseline in this session, so drift cannot be checked")
                continue
            if not others:
                continue
            time.sleep(a.rest)
            ok = bench(f"{track}-baseline", a.runs, session, pass_id, f"{track}-baseline-end") and ok
            result = drift(session, track)
            drifted = drifted or bool(result)
            ok = ok and result is not None
    summary(session)
    return 1 if not ok else 3 if drifted else 0

if __name__ == "__main__":
    sys.exit(main())
