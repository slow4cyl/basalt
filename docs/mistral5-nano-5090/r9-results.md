# R9 against upstream Basalt

[Illustrated guide](../mistral5-nano-5090.md) · [Native output and settings](r9-study.json) · [Context CSV](r9-context.csv) · [HTTP CSV](r9-http.csv) · [Replot](#verify-the-figures)

**December 26, 2026.** All comparisons use one overclocked RTX 5090 at a **600 W power limit**, AMD EPYC 4585PX, 48 GiB DDR5-8400, [Heretic MXFP4](weights.md), FP8 KV, spec 4, 15 workers, vision off and one request at a time. [Hardware and clocks](hardware.md). No expert weights spilled to disk.

| Build | Pinned source | Native engine SHA-256 |
| --- | --- | --- |
| Upstream Basalt | [81a9943788](https://github.com/jesdga95/basalt/commit/81a9943788697c9becc04f7c9dd0d956d32fa8be) | `4d760ab9117d78825e97ae2109570dc008f89871a9ad85118ddb88bdb97adc89` |
| R9 archive | [b8fded2db0](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/b8fded2db0a836b86cde653cc2a679d930519d9f) | `9141bc44c4ef009a24da130d63fa1bf1f8709a95c04e4fd565a3b7466124fe76` |

We took the upstream snapshot from `jesdga95/basalt` main at the start of the direct comparison. The [R9 source archive](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/basalt-zen5-5090-nano-0.11.0.9.tar.gz) embeds the tested source identifier `b8fded2db0`. A Git build can report its checkout hash. Both builds use identical Zen 5 and CUDA compiler flags with PGO and BOLT off. The same two native engines powered every chart.

## Native runs

<picture>
  <source media="(max-width: 700px)" srcset="images/r9-native-phone.png">
  <img src="images/r9-native-web.png" width="100%" alt="R9 versus upstream Basalt. Automatic placement gave R9 +22.7% for conversation. With identical placement the change was +9.1%.">
</picture>

Each placement used four fresh starts in upstream, R9, R9, upstream order. The summary takes the arithmetic mean of each build’s two engine rates. Both modes use seed 1, the same fixtures, the built-in warm-up, a 1,048,576-token limit and the same task order. The last two columns use the actual input counts. All rates are tokens/s.

### Automatic expert placement

| Tokens/s | Upstream | R9 | Change |
| --- | ---: | ---: | ---: |
| Conversation | 382.2 | 468.9 | +22.7% |
| Prose | 408.5 | 477.4 | +16.9% |
| Structured output | 1,736.6 | 2,060.4 | +18.6% |
| Read 14,856 tokens | 21,735.3 | 22,009.1 | +1.3% |
| Read 59,331 tokens | 23,737.5 | 23,813.5 | +0.3% |

| Build | GPU/layer | Slots | Chat | Prose | Structured | 14,856 | 59,331 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 · Upstream | 145 | 4959 | 389.56 | 407.50 | 1,741.26 | 21,687.60 | 23,827.70 |
| 2 · R9 | 163 | 5394 | 473.09 | 479.45 | 2,074.83 | 22,074.30 | 23,856.50 |
| 3 · R9 | 163 | 5394 | 464.68 | 475.35 | 2,045.88 | 21,943.90 | 23,770.40 |
| 4 · Upstream | 145 | 4959 | 374.82 | 409.58 | 1,731.90 | 21,783.00 | 23,647.30 |

### Fixed expert placement

| Tokens/s | Upstream | R9 | Change |
| --- | ---: | ---: | ---: |
| Conversation | 196.3 | 214.2 | +9.1% |
| Prose | 275.2 | 291.7 | +6.0% |
| Structured output | 388.5 | 404.7 | +4.2% |
| Read 14,856 tokens | 20,633.3 | 20,547.7 | -0.4% |
| Read 59,331 tokens | 23,586.2 | 23,718.2 | +0.6% |

| Build | GPU/layer | Slots | Chat | Prose | Structured | 14,856 | 59,331 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 · Upstream | 143 | 4147 | 197.24 | 275.16 | 389.13 | 20,633.30 | 23,619.00 |
| 2 · R9 | 143 | 4147 | 213.76 | 291.50 | 404.33 | 20,547.70 | 23,713.40 |
| 3 · R9 | 143 | 4147 | 214.58 | 291.81 | 405.13 | 20,547.70 | 23,722.90 |
| 4 · Upstream | 143 | 4147 | 195.36 | 275.26 | 387.97 | 20,633.30 | 23,553.40 |

Automatic placement lets each loader use available space. The GPU slots include temporary expert copies. In the controlled test both engines used [the same ranking](https://github.com/jesdga95/basalt/blob/81a9943788697c9becc04f7c9dd0d956d32fa8be/data/profiles/mistral5-72x512.prof), with 4,147 GPU slots and zero promotions or evictions. Disabling dynamic placement reduces throughput sharply on the repetitive structured task. The 14,856-token read was slightly slower on R9 in this mode. Two runs per engine are weak evidence for small changes.

### Reproduce the matched builds

Start with the [prerequisites](build.md#dependencies). In a fresh extraction of R9, run `./build-nano --jobs 14`. Check out the upstream revision in a separate directory and use the same CMake settings. The [study file](r9-study.json) includes the complete argument lists under `native_builds` and per-run engine counters under `native_runs`.

~~~bash
git init -q upstream
git -C upstream fetch --depth=1 https://github.com/jesdga95/basalt.git 81a9943788697c9becc04f7c9dd0d956d32fa8be
git -C upstream switch --detach FETCH_HEAD
cd upstream
cmake -S . -B build-nano-zen5 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_AR=/usr/bin/gcc-ar -DCMAKE_RANLIB=/usr/bin/gcc-ranlib \
  '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno -fno-reorder-blocks-and-partition' \
  '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno -fno-reorder-blocks-and-partition' \
  '-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG -Xcompiler=-march=znver5,-mtune=znver5' \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DBASALT_MODELS=mistral5 \
  -DBASALT_NVTX=OFF -DBASALT_PYTHON_ENV=OFF -DBASALT_CUDA_RUNPATH=ON
cmake --build build-nano-zen5 --parallel 14 --target basalt basalt-bench basalt-device
~~~

Set `PACK` to the absolute path of the [verified model](weights.md), `RANKING` to the absolute path of `data/profiles/mistral5-72x512.prof` in the upstream checkout and `LOGS` to a new empty directory per start. Run from each source root with the GPU idle.

~~~bash
placement=(--expert-cache auto)
# For the fixed pass use this assignment in place of the one above.
# placement=(--expert-cache 4147 --diag-tier-frozen --expert-profile "$RANKING")
bin/basalt-bench --engine bin/basalt --model "$PACK" --gpu 0 --spec 4 \
  --seed 1 -t conv,struct,prose -p 16384,65536 --logs "$LOGS" -o json -- \
  --kv fp8 --max-context 1048576 --max-running 1 --pool-workers 15 \
  --ram-reserve-mib 4096 --vram-reserve-mib 712 --prompt-cache-root 256 \
  --prompt-cache 9 --checkpoint-pool-mib 304 --conversation-cache-mib 2560 \
  --conversation-cache-slots 10 --conversation-cache-min-free-mib 6144 \
  "${placement[@]}" > "$LOGS/result.json"
~~~

## Context sweep

<picture>
  <source media="(max-width: 700px)" srcset="images/r9-context-phone.png">
  <img src="images/r9-context-web.png" width="100%" alt="Chat and prose from 1,024 to 1,047,552 input tokens. At the final length, R9 delivered 298.8 and 258.7 tokens/s respectively.">
</picture>

<picture>
  <source media="(max-width: 700px)" srcset="images/r9-reads-phone.png">
  <img src="images/r9-reads-web.png" width="100%" alt="Cold prefix times. At 1,047,489 tokens, upstream took 58.71 s and R9 took 56.81 s.">
</picture>

**The exception at 1M.** On the last prose prompt the engines generated different 256-token answers. Upstream accepted 149 of 214 draft tokens, taking 107 passes at 7.93 ms each. R9 accepted 104 of 286, taking 152 passes at 6.51 ms each. That explains why the faster individual passes still took longer in total. Cold reads also varied. At 32,768 tokens, the R9 prefix took 17.6 ms longer.

Each value reads **upstream → R9**. Both engines ran one complete sweep on the same 1M configuration, upstream first. The x-axis represents the nine measured lengths as equally spaced categories. We compare individual continuations, which can vary even with a fixed temperature.

| Input | Cold prefix (s) | Chat (tok/s) | Prose (tok/s) |
| --- | ---: | ---: | ---: |
| 1,024 | 0.606 → 0.306 | 310.0 → 381.1 | 388.5 → 496.6 |
| 8,192 | 0.604 → 0.485 | 338.7 → 433.6 | 395.4 → 477.6 |
| 32,768 | 1.345 → 1.363 | 319.2 → 385.5 | 410.7 → 474.5 |
| 65,536 | 2.742 → 2.665 | 326.5 → 413.6 | 375.2 → 455.4 |
| 131,072 | 5.665 → 5.490 | 316.4 → 392.3 | 391.6 → 425.9 |
| 262,144 | 12.061 → 11.670 | 295.3 → 410.7 | 293.1 → 433.5 |
| 524,288 | 25.452 → 23.845 | 266.9 → 354.8 | 248.9 → 371.2 |
| 786,432 | 40.364 → 38.025 | 254.5 → 345.6 | 244.6 → 334.5 |
| 1,047,552 | 58.715 → 56.810 | 264.5 → 298.8 | 301.8 → 258.7 |

A one-token request reads a fresh prefix of length L − 63 at each size L. We then send chat and prose prompts of length L. Each can generate up to 256 tokens. **36/36** reached the full length. Actual reuse, elapsed time, generated counts and token digests are in [the context CSV](r9-context.csv). Throughput divides the number generated by engine decode seconds. Prefix time uses `prompt_ms`. The repeated filler rotates between sizes. This tests speed and reuse on controlled text.

[Generate the exact inputs](context.py) with `python3 docs/mistral5-nano-5090/context.py`. Add `--commands` to emit native requests. Launch the executable with `--serve --model "$PACK" --max-running 1` and the 1M model options under `profiles` in [the study](r9-study.json). Skip `model`, `alias` and `vision`. Wait for `READY`, then send one request at a time and wait for `DONE` after each. End with `QUIT`.

## Server requests

<picture>
  <source media="(max-width: 700px)" srcset="images/r9-service-phone.png">
  <img src="images/r9-service-web.png" width="100%" alt="Six seeded chat and prose responses on both profiles. At the 1M limit upstream generated 428.1 tokens/s and R9 generated 509.9.">
</picture>

Each engine used its own Python server, the same locked dependencies and an empty cache directory on loopback. We sent one request at a time. R9 ran first at 64K and upstream ran first at 1M. Each server ran once per profile. The benchmark configs omit `fit-max-tokens` so output budget handling stays the same across builds. Both [R9 templates](setup.md#3-choose-a-profile) enable it.

Rates use all generated tokens, including reasoning, divided by total engine decode time. They exclude HTTP overhead and prompt processing. The combined rows pool the preceding two groups. Counts exclude marked warm-ups.

| Task | Replies | Upstream | R9 | Change |
| --- | ---: | ---: | ---: | ---: |
| 64K · Chat | 3 | 366.01 | 441.24 | +20.6% |
| 64K · Prose | 3 | 377.29 | 464.00 | +23.0% |
| 64K · Combined | 6 | 371.89 | 452.51 | +21.7% |
| 1M · Chat | 3 | 414.71 | 489.64 | +18.1% |
| 1M · Prose | 3 | 440.63 | 529.50 | +20.2% |
| 1M · Combined | 6 | 428.06 | 509.89 | +19.1% |
| 1M · JSON inventory | 3 | 1,329.58 | 1,032.33 | -22.4% |
| 1M · Document questions | 3 | 479.94 | 535.79 | +11.6% |

| Six replies | Tokens | Reasoning | Windows | Accepted | Drafted | At cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K · Upstream | 9,990 | 7,480 | 5,848 | 4,130 | 8,773 | 2/6 |
| 64K · R9 | 10,224 | 7,685 | 5,283 | 4,926 | 8,818 | 3/6 |
| 1M · Upstream | 9,924 | 7,518 | 5,112 | 4,801 | 9,249 | 0/6 |
| 1M · R9 | 10,004 | 7,514 | 5,046 | 4,946 | 9,368 | 2/6 |

The structured-output engine benchmark and the three HTTP JSON inventories have different prompts. All three visible inventory hashes agreed. Upstream accepted 4,586 of 4,738 drafts in 391 passes. R9 accepted 4,102 of 4,840 in 900 passes. This reduced its HTTP inventory throughput by 22.4% despite its higher rate on the native structured benchmark. The API test does not isolate a particular implementation change.

### Time to an answer

| 1M server | Upstream | R9 |
| --- | ---: | ---: |
| Six requests, wall time (s) | 23.80 | 20.09 |
| First streamed text (ms) | 108.3 | 74.3 |
| First visible answer (s) | 3.34 | 2.60 |
| 32 history turns, wall time (s) | 25.81 | 13.23 |

Wall time sums the individual request durations including HTTP and prompt processing. Stream timing stops at the first text, including reasoning. Visible timing waits for the first non-whitespace answer text. The two first-text times are medians over replies with that event. Different answer lengths and reasoning change how long a user waits.

### Checks and request order

| Check | Upstream | R9 |
| --- | ---: | ---: |
| History | 32/32 | 32/32 |
| Inventories | 3/3 | 3/3 |
| Document facts | 3/3 | 3/3 |
| Tool calls | 3/3 | 3/3 |
| Edits | 13/13 | 13/13 |

**32/32** history items had the same visible reply hash. **170/170** completion counts matched engine counters. Tool checks validate function names, arguments and format without running any tool.

At 64K we ran a warm-up, six seeded replies and eight plain-text requests. At 1M we added 33 history prompts including a warm-up, three JSON inventories, three long document checks, three tool calls and 13 edits. Both profiles used the same three chat and three prose inputs with a 1,792-token cap. The [HTTP CSV](r9-http.csv) includes flags, input and reply digests, finish reasons, token counts, timing and check results. The synthetic chat and check texts are private. The native and document inputs are public.

## Document tests

<picture>
  <source media="(max-width: 700px)" srcset="images/r9-cache-phone.png">
  <img src="images/r9-cache-web.png" width="100%" alt="Returning to 48,473 tokens took R9 2.87 s with the 64K profile and 0.66 s with 1M.">
</picture>

A fresh document is followed by an unrelated coding request, a return and a late edit. The bars time the three document reads including checkpoint restoration. They exclude decoding and the intervening request. A change near the start can invalidate the saved prefix.

### 48K inventory

| Seconds | Read | Return | Edit | Total | Reused on return / edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K · Upstream | 2.163 | 2.142 | 2.166 | 6.470 | 0 / 0 |
| 64K · R9 | 2.920 | 2.874 | 2.886 | 8.679 | 0 / 0 |
| 1M · Upstream | 2.010 | 1.996 | 2.053 | 6.058 | 0 / 0 |
| 1M · R9 | 1.895 | 0.661 | 0.656 | 3.212 | 32,768 / 32,768 |

### Smaller inventory

| Seconds | Read | Return | Edit | Total | Reused on return / edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K · Upstream | 0.571 | 0.548 | 0.554 | 1.673 | 0 / 0 |
| 64K · R9 | 0.584 | 0.523 | 0.531 | 1.639 | 0 / 0 |
| 1M · Upstream | 0.673 | 0.623 | 0.622 | 1.918 | 0 / 0 |
| 1M · R9 | 0.481 | 0.484 | 0.460 | 1.424 | 0 / 0 |

[Generate both inventories](cache-fixtures.py) with `python3 docs/mistral5-nano-5090/cache-fixtures.py` and send each JSON line to `/v1/completions` on the same server. [Eligibility conditions](changes.md) · [Memory snapshots](r9-study.json)

## Verify the figures

The [study JSON](r9-study.json) includes 8 native runs, the command lines, executable identifiers, server profiles and placement data. The paths `$PACK`, `$RANKING` and `$LOGS` replace machine-specific paths. Its digests cover [54 context requests](r9-context.csv) and [170 HTTP requests](r9-http.csv).

Run these commands from the updated checkout or the extracted guide directory. The first checks both CSV files, input hashes, executable identities, counts, run order, cache accounting and rates using Python’s standard library. The renderer uses Pillow 13 with FreeType and WOFF2 support. The charts use the [bundled Geist fonts](credits.md#artwork-typography-and-tooling).

~~~bash
python3 docs/mistral5-nano-5090/r9_data.py
python3 docs/mistral5-nano-5090/r9-charts.py --check
python3 docs/mistral5-nano-5090/r9-charts.py
~~~

[Data checks](r9_data.py) · [Chart code](r9-charts.py) · [Credits](credits.md) · [Build flags](build.md#reproduce-the-native-comparison)
