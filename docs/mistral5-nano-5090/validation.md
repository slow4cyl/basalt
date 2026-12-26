# Nano validation

[Release guide](../mistral5-nano-5090.md) · [Reproduce the checks](reproduce.md) · [Machine-readable results](candidate-checks.json)

## R9 checks

[Direct comparison with R6](r9.md#measurements) · [Per-run results](r9-comparison.json) · [Request data](r9-requests.csv) · [Checks and source revisions](r9-checks.json)

## R6 checks

See the [combined prompt and generation results](r6.md), [per-run measurements](r6-requests.csv) and [numerical checks](r6-checks.json). The comparison uses the R5 native engine as its baseline.

## R5 checks

The [R5 report](r5.md) covers structured copies, generation speed, serving and error handling.

## R4 checks

The [Christmas update](r4.md) records the final engine comparison, device-memory tests and scripted server checks. [Downloadable counts](r4-checks.json) cover the five changes.

## Fresh R3 checks

We built the portable and native Zen 5 recipes from [R3 `104b9ae258`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) in two separate clean checkouts. Both builds targeted SM 120 and omitted PGO and BOLT. Each ran on one RTX 5090. These checks compare two builds of R3. The [upstream study](upstream.md) and [server study](serving.md) answer different questions.

| Check | Result |
| --- | --- |
| CPU | 23/23 per build |
| GPU | 14/14 per build |
| Portable instruction dispatch | No AVX-512 functions outside the dispatched kernels |
| Python server tests | 271 tests and 764 subtests passed |
| Portable vocabulary head | 28/28 cases across 14 widths, 262,144 vocabulary rows and 3,072 input columns |
| Portable vision encoder | Pinned and streamed inputs produced identical planar arrays and encoded rows for one image |
| Portable vs Zen 5 greedy generation | 768/768 identical tokens across the conversation, structured and prose prompts |

The greedy check used temperature zero, FP8 KV, a 65,536-token limit and 4,292 fixed GPU slots. Both builds used the same expert ranking. This checks a small deterministic sample. The measured server sessions used automatic placement and different builds. The vision check used the repository’s [Basalt lockup](../../assets/basalt-lockup-dark.png). Both supplied server profiles leave vision off.

## 64K build comparison

| Task | 1 · Portable | 2 · Zen 5 | 3 · Zen 5 | 4 · Portable | Zen 5 vs portable mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conversation | 419.360 | 421.334 | 420.227 | 428.954 | -0.80% |
| Structured output | 1,557.790 | 1,511.020 | 1,557.560 | 1,486.750 | +0.79% |
| Prose | 425.679 | 416.493 | 424.839 | 431.256 | -1.82% |

The table shows tokens/s. The two builds started with 7,395 expert slots each. Throughput differences were small and moved in both directions. We saw no consistent advantage from choosing the Zen 5 build recipe in this 64K comparison. [Settings and four run records](benchmarks.json).

## Repository style check

`python3 tools/check_file_lines.py` flagged four files in R3 because they exceed upstream’s 1,000-line limit.

| File | Lines |
| --- | ---: |
| [expert_tier_plan.cpp](../../src/core/expert_tier_plan.cpp) | 1,060 |
| [prompt.cpp](../../src/models/mistral5/prompt.cpp) | 1,051 |
| [ops.cu](../../src/models/mistral5/kernels/ops.cu) | 1,011 |
| [expert_tier_lookup.cpp](../../src/core/expert_tier_lookup.cpp) | 1,005 |

R4 keeps the 1,000-line limit. It moves related functions into [growth](../../src/core/expert_tier_growth.inc), [fetch](../../src/core/expert_tier_fetch.inc), [prompt products](../../src/models/mistral5/prompt_products.inc) and [GDP launch](../../src/models/mistral5/kernels/gdp_launch.cuh) files included from the original translation units. The check passes on R4.

## Earlier work within the fork

The [archived results](checks.json) identify each source revision, tree and executable. The numbers below compare earlier builds of the fork and exclude the current upstream benchmark.

## R3 checkpoint recovery

The R3 build `104b9ae258` read a plain-text document, switched to another request, then returned to the document and processed an edit. We used FP8 KV, a 1,048,576-token limit, speculation level 4, 15 CPU workers and 4,292 frozen expert slots.

| Request | Input tokens | Tokens reused by R3 | Positions scored |
| --- | ---: | ---: | ---: |
| Return | 48,473 | 32,768 | 52 |
| Edit | 48,472 | 32,768 | 26 |

The reference was a diagnostic build based on Preview 2 that reread both prompts in full. We supplied the same continuation tokens to both engines. Each position included FP32 log probabilities for all 262,144 vocabulary entries. The SHA-256 digest of the complete stream, including positions and target tokens, matched.

These checks measure score consistency. In a separate experiment before R3, two diagnostic modes matched all forced scores but differed on one of nine freely generated replies. Answer quality and FP8 versus INT8 accuracy remain untested here.

## Earlier numerical checks

Preview 2 (`21ad71dc9f`) was the public starting point. R1 and R2 were later intermediate builds.

| Build | Comparison with Preview 2 | Exact rows |
| --- | --- | ---: |
| R1 `6f2d1f781e` | INT8 cache growth and FP8 control | 2,820 / 2,820 |
| R2 `10389b896b` | Same histories plus INT8 and FP8 boundary cases | 3,012 / 3,012 |

R2 matched the archived digests for the first 2,820 rows. Fresh paired runs covered the other 192. **Two staging assertions failed** at 53,568 staged rows. Both builds allocated three chunks where the test expected two. Source and log review showed that the 320-row threshold limits optional expansion. Ordinary allocation could already provide three chunks. The records retain the original failure.

## Historical prompt reading speed

We started a fresh process for each build and input length on one RTX 5090 at 600 W. Both used FP8 KV, automatic expert placement, a 1M context limit and 15 CPU workers. Neither engine reused any prompt tokens.

| Input tokens | Preview 2 | R2 | Time saved | Input throughput change |
| ---: | ---: | ---: | ---: | ---: |
| 8,842 | 522.1 ms | 520.6 ms | 1.5 ms | +0.29% |
| 524,288 | 27.2836 s | 24.2965 s | 2.9871 s | +12.29% |
| 1,043,037 | 63.3785 s | 56.8413 s | 6.5372 s | +11.50% |

Throughput is input tokens divided by engine prompt time. All 145 forced rows matched, as did expert hits and promotions. These single observations compare complete profiled builds. The short result is too close to establish a gain.
