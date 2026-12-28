# Running Qwen4-35B-A3B offline on a MacBook (M3 Max), and making it faster

## Main result

| Task | Baseline → optimized | Time saved | Speedup |
|---|---|---|---|
| **Four test prompts** (median of 5 runs) | **20.83 s → 16.18 s** | **22%** | **1.29x** |
| Rewriting a code file (single demo run) | 25.73 s → 6.92 s | 73% | 3.7x |

Optimized means MTP (2 draft tokens) + batch 2048, plus `ngram-mod` for the rewrite. `ngram-mod` gave no real gain on new questions.

llama.cpp + Metal, 64 GB memory, no internet needed once the model is downloaded.

**Summary:** Qwen4-35B-A3B runs fully offline on an M3 Max MacBook. MTP + batch 2048 cut the time for new questions by 22%; adding `ngram-mod` made rewriting code or text about 2x faster again.

## Results

| What | Before → after | Measured how |
|---|---|---|
| Four test prompts: MTP (2 draft tokens) + batch 2048, against the baseline | 20.83 → 16.18 s (22% less) | 5 runs each, medians |
| Three rewrite tasks: adding `ngram-mod` to the above | 25.40 → 12.60 s (about half) | 3 runs each, medians |
| Time to first token, second question on a long text: prompt cache | 4.22 → 0.62 s | 5 runs, baseline setup; with MTP + batch 2048 it was 3.92 → 2.22 s |

Quality check (20 auto-graded questions): 20/20 for the baseline and for the chosen setup. It is a quick check, not a benchmark.

Full method, numbers and limitations: [REPORT.md](REPORT.md).

## A trap worth knowing about

With `ngram-mod`, my benchmark showed the four prompts dropping from about 16 s to 8 s. That was not real: the benchmark repeated the same prompts, so the server copied its own earlier replies. On the first request of each prompt there was no real gain. `bench_rewrite.py` sends each prompt once per server start.

## Run it

```sh
brew install llama.cpp
llama download -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --no-mmproj   # about 36 GB
python3 demo.py --prompt-file prompts/5_rewrite_code.txt --max-tokens 2048 --optimized gpu-mtp2-ub2048-ngram
```

- Python 3 standard library only. Tested with llama.cpp 1.2.0 (build 13368).
- The model needs a lot of memory; this was tested on 64 GB only.
- `python3 run_bench.py --list` shows all configurations. The scripts expect the charger to be plugged in.

## Files

| File | Purpose |
|---|---|
| `run_bench.py` | Benchmark harness |
| `bench_rewrite.py` | Rewrite tasks, without the repeated-prompt trap |
| `prompt_cache_test.py` | Prompt cache on and off |
| `quality_check.py` | 20-question check |
| `demo.py` | Baseline against optimized, side by side |
| `results/*.jsonl` | Raw data. `raw.jsonl` also holds trial, smoke and an invalid CPU run (`cpu1`); the report says which sessions count |

## Why some test inputs are in Vietnamese

The test covers Vietnamese use, so several prompts, the quality questions and the recorded model replies are in Vietnamese. They are kept as measured: translating them would no longer match the results.

## Caveats

One machine, a 30 W charger (too small for this Mac), and no restart before measuring. Treat the numbers as indicative.

The model is not included; see its page on Hugging Face for its licence.
