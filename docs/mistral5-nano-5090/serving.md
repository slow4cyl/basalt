# Nano serving on one RTX 5090

**Historical R3 measurements.** [See R9 vs upstream Basalt and the 1M sweep](r9-results.md) · [R9 illustrated guide](../mistral5-nano-5090.md)

[Release guide](../mistral5-nano-5090.md) · [Hardware](hardware.md) · [Matching compiler flags](upstream.md) · [All serving data](serve-results.json) · [Context CSV](context.csv)

**R3 reference.** These results predate [the R4 update](r4.md). The comparison builds and numbers are unchanged.

**435.3 → 543.2 tokens/s across 20 unseeded replies** (+24.8%). Each build answered ten chat prompts and ten prose prompts at a 1M context limit. Those prompts were short. Decode speed includes reasoning. Median time to the first visible answer went from **7.91 s to 7.06 s**.

Both builds targeted Zen 5 on the same [EPYC 4585PX and 600 W RTX 5090](hardware.md). Both used the same [Heretic MXFP4 pack](weights.md), FP8 KV, one slot, 15 CPU workers and `--spec 4`. Automatic expert placement, the expert ranking file, server code and compilation profiles all contribute to these numbers.

| Build | Engine source | CPU build |
| --- | --- | --- |
| Upstream | [d7f166a2bb](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) | GCC Zen 5 with link-time optimization |
| Christmas Edition (R3) | [104b9ae258](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) | GCC Zen 5 with link-time optimization, [profile-guided optimization and BOLT](profiles.md) |

Use the [native benchmark](upstream.md) to compare both releases with matching compiler options. The [validation record](validation.md) explains the separate forced-token and checkpoint checks.

## Chat and prose

<picture>
  <source media="(max-width: 700px)" srcset="images/service-phone.png">
  <img src="images/service-web.png" alt="Across 20 replies, upstream generated 435.3 tokens per second and R3 generated 543.2. Median time to visible text was 7.91 s versus 7.06 s." width="100%">
</picture>

The [1M server](nano-1m.json) processed 33 history checks, including a warm-up, and one additional warm-up before these 20 requests. The client alternated chat and prose, reversing each successive pair. The token limit was 6,144 per reply. It sent the same request bodies to each build, with no seed or sampling overrides.

| Workload | Upstream tok/s | R3 tok/s | Change | Mean ms/window | Tokens/window | Median visible answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 405.6 | 502.5 | +23.9% | 4.511 → 3.890 | 1.830 → 1.955 | 6.01 s → 3.56 s |
| Prose | 454.9 | 565.6 | +24.3% | 4.514 → 4.039 | 2.053 → 2.284 | 9.86 s → 8.67 s |
| Combined | 435.3 | 543.2 | +24.8% | 4.513 → 3.985 | 1.964 → 2.164 | 7.91 s → 7.06 s |

| All 20 requests | Upstream | R3 |
| --- | ---: | ---: |
| Generated tokens | 71,306 | 71,356 |
| Reasoning tokens | 62,870 | 62,967 |
| Decode windows | 36,298 | 32,966 |
| Accepted drafts | 34,996 | 38,373 |
| Offered drafts | 64,253 | 66,441 |
| Decode time | 163.81 s | 131.36 s |
| Prompt time | 1.82 s | 1.31 s |
| Total request time | 165.85 s | 132.90 s |
| First streamed text, median | 108.1 ms | 77.2 ms |
| Replies with visible text | 20/20 | 20/20 |
| Reached the output limit | 0/20 | 0/20 |

Total request time fell by **32.96 s** across the 20 replies. R3 decoded faster on **20/20** requests. Each build sampled its own replies. For the same prompt mix, a paired bootstrap gave a central 95% range of **+21.0% to +29.0%** for the pooled throughput change. This measures sensitivity to the chosen prompts. With one completed session per build it cannot estimate run-to-run variance.

## Seeded requests and answer checks

The 1M server continued with one warm-up and the same 20 prompts using fixed seeds and a 1,792-token cap. The separate [64K session](nano-64k.json) used the same warm-up and the first six seeded prompts. Both sessions also included the plain-text document sequence below. The short trial has only three chat and three prose requests. Its estimates can move with reply length.

| Session | Requests | Upstream tok/s | R3 tok/s | Change | Reached the cap, upstream → R3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K chat + prose | 6 | 402.3 | 444.6 | +10.5% | 2 → 0 |
| 1M chat | 10 | 406.2 | 489.6 | +20.5% | 1 → 0 |
| 1M prose | 10 | 429.3 | 539.7 | +25.7% | 4 → 6 |
| 1M chat + prose | 20 | 418.3 | 516.0 | +23.3% | 5 → 6 |
| 1M JSON inventories | 3 | 686.9 | 1,036.9 | +50.9% | 0 → 0 |
| 1M document questions | 3 | 445.3 | 544.3 | +22.2% | 0 → 0 |

The 1M checks used fixed expected values. No external tool ran. The inventory test compares parsed JSON, including row order. The document test searches the visible answer for three expected facts. It does not grade the rest of the advice.

| Check | Upstream | R3 |
| --- | ---: | ---: |
| History and edits, warm-up excluded | 32/32 | 32/32 |
| All 72 rows correct, 4,096-token cap | 3/3 | 3/3 |
| All three facts found, 3,072-token cap | 3/3 | 3/3 |
| Tool name, ID count and city argument | 3/3 | 3/3 |
| Correct response to the system-document question | 13/13 | 13/13 |

## Document returns and edits

The same synthetic inventory appears twice with different questions. Between them the client switches to an unrelated coding request. The final input adds a word three quarters of the way through the report. Times below cover the engine's entire **prompt phase**, including cache work. The first read asks for a summary, the return asks for three records and the edit asks for two paragraphs. Wall time also includes generation.

<picture>
  <source media="(max-width: 700px)" srcset="images/cache-phone.png">
  <img src="images/cache-web.png" alt="The three 1M-profile inventory reads took 6.32 s upstream and 3.30 s on R3. On return R3 reused 32,768 tokens." width="100%">
</picture>

| Profile | Report operation | Input | Tokens reused, upstream → R3 | Upstream prompt | R3 prompt | Wall time, upstream → R3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | First read | 48,473 | 0 → 0 | 2,101.9 ms | 1,945.8 ms | 2.47 s → 2.36 s |
| 1M | Return | 48,473 | 0 → 32,768 | 2,085.6 ms | 680.6 ms | 2.44 s → 0.95 s |
| 1M | Late edit | 48,472 | 0 → 32,768 | 2,136.2 ms | 672.6 ms | 2.67 s → 1.10 s |
| 64K | First read | 48,473 | 0 → 0 | 2,164.4 ms | 2,927.8 ms | 2.61 s → 3.33 s |
| 64K | Return | 48,473 | 0 → 0 | 2,143.0 ms | 2,880.0 ms | 2.52 s → 3.16 s |
| 64K | Late edit | 48,472 | 0 → 0 | 2,169.8 ms | 2,893.2 ms | 2.59 s → 3.24 s |

Across all three 1M report reads, including the first read, the difference was **3.02 s saved** (6.32 s → 3.30 s). This excludes the unrelated coding turn. On return R3 processed 15,705 fresh tokens. The [R3 checkpoint](changes.md) requires a spare checkpoint and an eligible plain-text prompt with a suitable pass boundary. This sequence exercises that specific path.

**At 64K, R3 took 2.22 s longer** (6.48 s → 8.70 s). Both builds reread the full report. The 64K engine logs show upstream grouping six 8,192-row chunks per pass and R3 grouping two 4,096-row chunks. These are different placement and staging choices. The [separate validation checks](validation.md) cover the contents of the checkpoint on a diagnostic reference.

Two controls show where the checkpoint did less. The smaller inventory uses the same generator. The system-message test repeats a warehouse catalog, changes a station code near the end, then requests a code from the original version. The HTTP requests carry fixed assistant history, so a different sampled answer cannot change the next prompt.

| Additional 1M example | Input | Tokens reused, upstream → R3 | Upstream prompt | R3 prompt |
| --- | ---: | ---: | ---: | ---: |
| Small inventory return | 9,543 | 0 → 0 | 625.9 ms | 489.4 ms |
| Small inventory edit | 9,542 | 0 → 0 | 631.6 ms | 459.0 ms |
| Same system message | 56,691 | 56,676 → 56,676 | 132.4 ms | 61.0 ms |
| Changed station code | 56,692 | 0 → 0 | 2,577.2 ms | 2,362.0 ms |
| Original system message | 56,690 | 56,676 → 56,676 | 134.1 ms | 59.1 ms |

### History checks in the 1M session

Across 32 history and editing requests, both builds returned the same visible answers. Including the reasoning text, 16 of 32 matched. Total request time fell from **27.14 s to 13.06 s**, saving 14.08 s. The engine reused 466,339 input tokens upstream and 567,744 on R3.

| Tokens reused per request | Requests | Upstream prompt total | R3 prompt total |
| --- | ---: | ---: | ---: |
| Zero on both | 16 | 10.07 s | 5.67 s |
| Same nonzero count | 11 | 4.01 s | 1.43 s |
| More on R3 | 4 | 5.12 s | 0.54 s |
| Fewer on R3 | 1 | 0.06 s | 0.02 s |
| **All history checks** | **32** | **19.26 s** | **7.67 s** |

Prompt time also improved on requests where neither build reused any tokens. This comparison cannot isolate the effect of caching alone.

## Generation rate by input length

A fresh process per build used the [1M settings](nano-1m.json) and ascending input lengths. Each length has one conversation and one prose reply, both greedy, with a 256-token cap. The fixture repeats existing text, so the rates describe this input pattern. A real chat has different repetition, attention and draft acceptance.

<picture>
  <source media="(max-width: 700px)" srcset="images/context-phone.png">
  <img src="images/context-web.png" alt="At 1,047,552 input tokens, the chat rate was 259.5 tokens per second upstream and 288.8 on R3. Prose ran at 250.0 and 309.5." width="100%">
</picture>

| Prompt tokens | Chat upstream | Chat R3 | Change | Prose upstream | Prose R3 | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 302.2 | 392.5 | +29.9% | 388.6 | 468.5 | +20.6% |
| 8,192 | 356.3 | 422.4 | +18.6% | 408.4 | 468.2 | +14.6% |
| 32,768 | 337.6 | 368.6 | +9.2% | 400.6 | 462.9 | +15.6% |
| 65,536 | 341.4 | 415.0 | +21.6% | 390.0 | 461.1 | +18.2% |
| 131,072 | 310.9 | 382.0 | +22.9% | 386.3 | 427.1 | +10.6% |
| 262,144 | 326.7 | 425.5 | +30.2% | 373.7 | 446.5 | +19.5% |
| 524,288 | 317.9 | 351.6 | +10.6% | 316.6 | 357.4 | +12.9% |
| 786,432 | 295.2 | 341.6 | +15.7% | 307.7 | 342.8 | +11.4% |
| 1,047,552 | 259.5 | 288.8 | +11.3% | 250.0 | 309.5 | +23.8% |

The 18 questions generated 4,608 tokens upstream and 4,608 on R3. Ordered token IDs matched for 0/9 chat replies and 0/9 prose replies. Equal input token IDs do not ensure the same output when placement and arithmetic differ. The [CSV](context.csv) includes actual output lengths, stop reasons, draft counts and input and output digests.

### Reading each prefix

For a target length *L*, an initial one-token request first processes *L* − 63 input tokens. The two questions then share this prefix. We measured reuse on each request. The preparatory token is excluded from chat and prose rates. The table reports the gross prompt time for the initial request alone. Positive values in the last column indicate time saved.

| Prefix tokens | Reused on prefix, upstream → R3 | Upstream | R3 | Seconds saved by R3 |
| ---: | ---: | ---: | ---: | ---: |
| 961 | 0 → 0 | 0.632 s | 0.290 s | +0.342 |
| 8,129 | 0 → 0 | 0.616 s | 0.485 s | +0.131 |
| 32,705 | 0 → 0 | 1.405 s | 1.369 s | +0.036 |
| 65,473 | 0 → 0 | 2.871 s | 2.667 s | +0.204 |
| 131,009 | 0 → 0 | 6.035 s | 5.620 s | +0.415 |
| 262,081 | 0 → 0 | 12.877 s | 11.938 s | +0.939 |
| 524,225 | 0 → 0 | 26.864 s | 24.426 s | +2.439 |
| 786,369 | 0 → 0 | 42.459 s | 38.921 s | +3.538 |
| 1,047,489 | 0 → 0 | 59.543 s | 57.857 s | +1.686 |

At 1,047,489 tokens, the first read saved **1.69 s** (2.8% less time). Each build read this prefix once.

## How we measured

- **Order.** One process at a time. The 64K session ran upstream then R3, the 1M HTTP session ran R3 then upstream and the native context sweep ran upstream then R3. A process signal interrupted a separate R3 session after 47 requests. We excluded all 47 and started the complete 1M pair in fresh processes.
- **Placement.** In the 64K session, the loader reported 217 → 237 GPU experts per layer, upstream → R3. In the 1M session it reported 143 → 163. These counts describe loading. Available memory, temporary expert copies and the prompt workspace can change placement during a request. Both builds kept active weights in GPU or system memory.
- **Controls.** Each HTTP process used its own server tree, the same Python dependencies and an empty cache directory. The private clients used loopback, one outstanding request and text only. The [64K](nano-64k.json) and [1M](nano-1m.json) presets match Preview 2, including the 712 MiB VRAM reserve, 4,096 MiB host reserve and 6,144 MiB conversation-cache floor in the 1M preset. The two presets differ in more than their context limits.
- **Reading the rates.** For each group, divide total generated tokens by the sum of engine decode seconds. Prompt time, HTTP setup and gaps between requests are excluded. Mean milliseconds per window uses total decode milliseconds divided by total engine windows. The window token count comes from the same API counters. Different numbers of accepted drafts change throughput.
- **Waiting for text.** First stream time starts before sending the HTTP request and ends with the first reasoning or answer text. First visible time ends with the first non-whitespace answer text. The median uses only responses with that event. The combined median pools all eligible replies. Wall time includes sending the request, prompt processing and generation through the stream terminator or complete response. The aggregate sums individual durations and excludes inter-request gaps.
- **Prompt time.** `prompt_ms` includes the cost of restoring a checkpoint. We use the full prompt time for comparisons. For multi-stage chat, a reported net read duration can describe only the last continuation. `fresh_tokens` is the prompt size less the reported cache hit. We do not divide a whole document's tokens by one continuation's time.
- **Counters.** We checked response token counts against engine status and compared returned timing objects with the corresponding status values, excluding the status timestamp. Some upstream window diagnostics interleaved lines from two append streams in [the session pool](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/src/program/serve/session_pool.cpp#L489-L492) and [the slot loop](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/src/program/serve/slot_window.cpp#L473-L489). We use request-level counters and omit a cross-build window p99.
- **Prompt sensitivity.** We followed [Preview 2's procedure](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/a2cf3723c171e90d4730175be2424e2998d1cb73/docs/mistral5-nano-5090/validation.md#L71-L75). Python `random.Random(41241)` drew ten chat pairs and ten prose pairs with replacement, using `choice` within each group in that order. We recomputed both pooled rates 4,000 times and took the 100th and 3,900th sorted changes. This resamples the saved responses without generating additional replies.

### Fixture sources and order

1. **Private synthetic serving prompts.** The [Preview 2 protocol](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/a2cf3723c171e90d4730175be2424e2998d1cb73/docs/mistral5-nano-5090/validation.md#server-measurements) and [measurements](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/a2cf3723c171e90d4730175be2424e2998d1cb73/docs/mistral5-nano-5090/measurements.json) document the earlier fixtures. The 1M order here was 33 history and editing checks, a warm-up, 20 unseeded chat and prose prompts, a seeded warm-up, 20 seeded prompts, three inventories, three document questions, [three simulated tool calls and 13 system-message checks](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/a2cf3723c171e90d4730175be2424e2998d1cb73/docs/mistral5-nano-5090/validation.md#structured-output-documents-and-tools), then the eight public plain-text requests. Seeded chat and prose prompts use 39,291 + 123 × index, with index 0 for the warm-up. Document questions continue that sequence at indices 21 to 23. JSON inventories use seeds 56,781 through 56,783 and temperature zero. The 64K session used the seeded warm-up, six seeded prompts, then the eight plain-text requests. No private chats or real tool payloads entered either test. The original synthetic serving text and answers remain private.
2. **Public plain text.** [cache-fixtures.py](cache-fixtures.py) contains the exact generated inventories and the two coding switches. Each inventory uses its own seeded random generator. From the repository root, run `python3 docs/mistral5-nano-5090/cache-fixtures.py` and send the eight JSON lines in order to `/v1/completions`. Use temperature zero and the specified output caps. Replaying this set alone can change memory pressure and checkpoint survival.
3. **Public native prompts.** We used the [upstream chat](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/data/bench/mistral5/conv.ids), [prose](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/data/bench/mistral5/prose.ids) and [prefill](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/data/bench/mistral5/prefill.ids) IDs, byte-identical in both builds. [Preview 2's generator](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/a2cf3723c171e90d4730175be2424e2998d1cb73/docs/mistral5-nano-5090/context.py) supplied the lengths and templates. We kept the first 14 IDs, rotated the repeated filler to a distinct starting ID for each size and added the prefix request. The [current generator](context.py) checks all three fixture hashes. The changed prefill sequence makes this a new measurement.
4. **Protocol.** From the source root run `python3 docs/mistral5-nano-5090/context.py` to print lengths and input hashes. Add `--commands` to emit the native commands. Use `bin/basalt` upstream or `bin/basalt-bolt` for the [profiled R3 build](profiles.md). Pass `--serve --model "$PACK" --max-running 1` and the flags from the model entry in [nano-1m.json](nano-1m.json), omitting `alias`, `vision` and `model`. Wait for `READY`. Send one command at a time and wait for `DONE` before the next. End with `QUIT`. See [the upstream counters](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/src/program/serve/request_finish.cpp#L134-L167) and [API timing fields](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/serve/service_core.py#L156-L181).

### Verify the figures

[serve-results.json](serve-results.json) contains per-request counts, group totals, warm-up flags, source revisions, profile identifiers and binary hashes. For held-back text, `fixture_sha256` hashes the ordered list of SHA-256 request digests with one lowercase hexadecimal digest and a newline per request. Request digests use UTF-8 JSON with sorted keys, no padding and no ASCII escaping. Raw token digests in [context.csv](context.csv) hash comma-separated decimal IDs without a trailing newline.

Run `.venv/bin/python docs/mistral5-nano-5090/render-serve.py --check` from the source root to validate counts, rates, context hashes and label placement. Omit `--check` to regenerate the figures with [the plot source](render-serve.py), the bundled [Geist fonts](../../serve/web/fonts/OFL.txt) and Pillow 13 with WOFF2 support.
