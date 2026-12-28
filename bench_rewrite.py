#!/usr/bin/env python3
"""Flash attention off and ngram-mod against MTP 2 + batch 2048, on rewrite tasks.

Each prompt is sent once per server start, so ngram-mod cannot replay an earlier
identical request. Rows go to results/rewrite.jsonl. Standard library only.
"""
import json, re, statistics, sys

import run_bench as rb

CONFIGS = ["gpu-mtp2-ub2048", "gpu-mtp2-ub2048-fa-off", "gpu-mtp2-ub2048-ngram"]
REPEATS = 3
MAX_TOKENS = 2048
OUT = rb.ROOT / "results" / "rewrite.jsonl"


def rewrite(source, instruction):
    """A task whose reply mostly repeats the input."""
    return f"{instruction} Chỉ trả về toàn bộ nội dung sau khi sửa, không giải thích.\n\n{source}", None


def tasks():
    code = (rb.ROOT / "quality_check.py").read_text(encoding="utf-8").strip()
    name = re.search(r"^def (\w+)", code, re.M).group(1)
    bench = (rb.ROOT / "run_bench.py").read_text(encoding="utf-8")
    part = bench[bench.index("def sh(cmd):"):bench.index("class SwapWatch:")].strip()
    text = (rb.ROOT / "prompts" / "3_summary_vi.txt").read_text(encoding="utf-8")
    text = "\n\n".join(text.split("\n\n")[1:6]).strip()
    plain = lambda f: ((rb.ROOT / "prompts" / f).read_text(encoding="utf-8").strip(), None)
    return {
        "code_rename": rewrite(code, f"Đổi tên hàm `{name}` thành `{name}_v2` ở mọi chỗ."),
        "code_rename_2": rewrite(part, "Đổi `vm_stat` thành `read_vm_stat` ở mọi chỗ."),
        "text_edit": rewrite(text, "Thay mọi cụm \"Hợp tác xã\" bằng \"HTX\"."),
        "new_question": plain("1_qa_vi.txt"),
        "new_code": plain("2_python.txt"),
    }


def unfence(s):
    m = re.fullmatch(r"```\w*\n(.*?)\n?```", s.strip(), re.S)
    return (m.group(1) if m else s).strip()


def main():
    rb.handle_signals()
    rb.keep_awake()
    todo = tasks()
    rows = []
    for rep in range(REPEATS):
        for name in CONFIGS:
            cmd = rb.CONFIGS[name] + ["--cache-ram", "0"]
            with rb.server(cmd, rb.log_file("rewrite", f"{name}-r{rep}")) as (proc, _):
                rb.chat("Say OK.", max_tokens=4)
                for task, (prompt, _) in todo.items():
                    res = rb.measure(proc.pid, prompt, max_tokens=MAX_TOKENS)
                    row = {"config": name, "repeat": rep, "task": task, "time": rb.now(),
                           "power": rb.power_state(), **res}
                    rows.append(row)
                    with OUT.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"r{rep} {name} {task}: {res['total_s']:.2f} s, {res['timings']['predicted_n']} tok", flush=True)
    base = {r["task"]: r["output"] for r in rows if r["config"] == CONFIGS[0] and r["repeat"] == 0}
    for task in todo:
        for name in CONFIGS:
            v = [r for r in rows if r["config"] == name and r["task"] == task]
            med = lambda f: statistics.median(f(r) for r in v)
            print(f"{task:14} {name:24} total {med(lambda r: r['total_s']):6.2f} s "
                  f"[{min(r['total_s'] for r in v):.2f}-{max(r['total_s'] for r in v):.2f}] "
                  f"ttft {med(lambda r: r['ttft_s']):.2f} tok {v[0]['timings']['predicted_n']} "
                  f"same_as_base {sum(r['output'] == base[task] for r in v)}/{len(v)}")


if __name__ == "__main__":
    sys.exit(main())
