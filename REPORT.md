# Qwen4-35B-A3B on an M3 Max: speed optimization report (28 December 2026)

## Result
**Chosen setup: MTP with 2 draft tokens, batch size 2048 and `ngram-mod`, on the GPU.** On new questions, MTP with batch 2048 cut the total time for the four test prompts from 20.83 s to 16.18 s (22%). On three rewrite tasks, adding `ngram-mod` halved the time again (25.40 → 12.60 s against MTP with batch 2048). Quality check: 20/20, as for the baseline.

## Machine
Apple M3 Max (16 CPU cores, 40 GPU cores, 64 GB), macOS 15.7.9. llama.cpp 1.2.0 (build 13368, commit 7b923e60a), Metal. Model: `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (4-bit; 36.24 GB with the n-gram table).

## Method
4 fixed prompts (Vietnamese question, Python code, Vietnamese summary of 3,782 tokens, JSON extraction); temperature 0, seed 42, at most 256 output tokens; prompt cache off; 1 warm-up and 5 measured runs; 60 s rest. "Total" is the sum of the four median request times.

## Baseline and MTP 2 + batch 2048 (session `final`)
| Prompt | TTFT, s (base → opt) | Prompt speed, tok/s | Generation, tok/s | Total, s: median [min–max] |
|---|---|---|---|---|
| Vietnamese question | 0.20 → 0.21 | 268 → 256 | 58.2 → 66.7 | 4.20 [4.20–4.21] → 3.70 [3.69–3.71] |
| Python code | 0.21 → 0.22 | 284 → 272 | 58.0 → 94.6 | 4.61 [4.59–4.61] → 2.91 [2.91–2.92] |
| Vietnamese summary | 4.02 → 4.06 | 941 → 933 | 57.2 → 77.6 | 8.45 [8.17–8.52] → 7.32 [7.09–7.36] |
| JSON extraction | 0.31 → 0.32 | 634 → 605 | 57.9 → 98.0 | 3.58 [3.56–3.58] → 2.25 [2.25–2.26] |

The gain is in generation: total time fell 12% (Vietnamese question) to 37% (Python, JSON), while time to first token was slightly worse on all four. The answers were identical to the baseline's on all four prompts. Peak RSS 24.7 → 25.0 GiB; system wired 27.6 → 28.6 GiB; load time (file already in the macOS cache) 2.05 → 2.24 s; MTP acceptance 72.8%.

## Single changes (session `gpu1`, s; baseline 20.85 to 20.59)
- **MTP 1 / 2 / 3: 17.68 / 16.19 / 16.30** (acceptance 83.8 / 72.8 / 61.4%). This is the setting that works.
- **Batch 2048 / 1024 / 512: 20.14 / 20.25 / 20.57.** Small gain alone (long prompt read at 1,132 against 1,008 tok/s), none measurable on top of MTP (16.19 → 16.18 s).
- **No clear gain:** flash attention on 20.53, off 19.78 (not comparable: one reply was shorter); 8-bit KV cache 21.26; n-gram table in RAM 20.58 (about 9 GiB more RSS).

## Follow-ups on MTP 2 + batch 2048
Four test prompts (session `follow1`; baseline 20.66 s, MTP 2 + batch 2048 16.15 s): flash attention off 14.74 s, MTP 3 15.79 s, draft cutoff 0.75 16.43 s. `ngram-mod` showed 8.27 s, which is inflated by repeating prompts (first requests: 15.71 against 15.78 s).

Each prompt sent once per server start (`bench_rewrite.py`, medians of 3, seconds):

| Task | MTP 2 + batch 2048 | + flash attention off | + `ngram-mod` |
|---|---|---|---|
| Rename a function, long file | 15.87 | 16.27 | 7.24 |
| Rename a function, short piece | 2.80 | 2.80 | 1.89 |
| Edit a Vietnamese text | 6.73 | 6.54 | 3.47 |
| New question | 5.42 | 3.82 (shorter reply) | 5.34 |
| New code | 8.15 | 9.21 (longer reply) | 8.18 |

`ngram-mod` replies matched the reference on all five and the rewrites were correct (read by hand). It helps only when the reply repeats the input; long server sessions were not tested.

## Prompt cache (experiment E, baseline)
Time to first token of a second question about the same long text: **4.22 s with the cache off, 0.62 s with it on** (medians of 5; 3,252 tokens reused). Runs 3–5 had sharp slowdowns (battery at 9%, cause not verified); runs 1–2 agree with the result. With MTP 2 + batch 2048 the gain was smaller: 3.92 → 2.22 s (1,720 tokens reused); not tested with `ngram-mod`.

## Quality and demo
- 20 auto-graded questions (10 Vietnamese, 5 math, 5 JSON): 20/20 for both. A quick check only. In one benchmark run read by hand, the summary (same text from both setups) had a factual error (a held batch of vegetables reported as destroyed), and the Python answer was cut off at 256 tokens.
- `demo.py` on the rewrite prompt (one run): 25.73 s on the baseline, 6.92 s with the chosen setup. With Wi-Fi off, on battery: 25.60 → 6.94 s.

## Limitations
- **Undersized charger (30 W, read from `pmset -g ac`; not stored in the raw data).** The battery drained under load. It may have affected timings.
- **Baseline drift over 5%** in both sessions, on the long prompt only: the first baseline read it about 7–8% slower than the re-run (TTFT 4.02 vs 3.75 s in `final`). Cause unknown; total time differed by about 1%.
- The Mac was not restarted (about 11 GB of swap already in use) and other apps were open during at least part of the measurements.

## Not done
- **CPU and MLX:** left out of scope. A CPU run in the raw data (started at 12% battery, stopped by hand after speeds collapsed) is not valid.
- **NPU:** not supported for this setup. [Anemll Forge](https://github.com/Anemll/anemll-forge/tree/qwen4-35B) lists a Qwen4 package that needs macOS 27. This Mac runs macOS 15.7.9.

## Final optimized command
```
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --offline --no-mmproj -c 8192 \
  --parallel 1 --jinja --reasoning off \
  --load-mode mmap --lazy-mode on -ngl all -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 -b 2048 -ub 2048 --port 8080
```
Raw data: `results/`.
