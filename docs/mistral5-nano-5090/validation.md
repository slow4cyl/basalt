# How we tested Mistral 5 Nano on Basalt 0.11.0

[Release guide](../mistral5-nano-5090.md) · [Model and conversion](weights.md) · [Measurements](measurements.json) · [Checks](checks.json) · [Chart sources](figures.md)

## Which build produced each number?

| Question | Build and test |
| --- | --- |
| How quickly did this system answer? | Locally profiled server, [1M settings](nano-1m.json), 10 chat and 10 prose requests. |
| How does Preview 2 compare with upstream? | [Automatic and fixed expert placement](upstream.md) on the portable builds, two runs per build for each placement policy. |
| What did the Zen 5 option change? | Two public helper builds at 64K on the same CPU. Four complete benchmark runs in alternating order with the middle build repeated. |
| How fast is generation after a long prompt? | Zen 5 helper, 18 runs on a warm 1M engine. |
| Did the builds produce the same tokens? | Matched, fixed expert placement, greedy decoding on the two public builds. |
| Did the probability distribution change? | Forced tokens on the previous local installation and on the profiled release with the same Heretic weights. |

All measurements used one GeForce RTX 5090 with a 600 W power limit. Tests ran one at a time. The profiled executable used GCC 16.2.1, CUDA 13.5, SM 120, `-O3 -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno` on the main host path, GCC profile training and LLVM BOLT. The [host build guide](../building.md#optional-host-optimizations) describes the independent options. Do not copy these CPU instruction flags to an unknown machine. The public helpers leave runtime instruction detection in place. The release contains no binary, trained profiles from this host or model weights.

### Source identity

- Upstream [v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) · `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`
- Tested [engine](https://github.com/slow4cyl/basalt/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8) · `21ad71dc9f66421bc39b750d02fb64e816d226e8`
- Tested Git tree · `9db1ccc53212db4ea212d374f309524c5cac1196`
- Profiled executable SHA-256 · `60152a8d829c9cbc0eae50486f1015cf3a7eff406f4afcbb7b5340a1fb505d93`

The release commit adds documentation, example settings, figures, chart scripts and result data. To verify the engine independently, run the following in a clean checkout of the upstream repository at `14a54d7236` with the [engine patch](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/nano-engine.patch) one directory above it. This uses a temporary Git index so the checkout stays unchanged.

~~~bash
(
  set -eu
  index_dir=$(mktemp -d)
  export GIT_INDEX_FILE="$index_dir/index"
  git read-tree 14a54d72362ff3c92d15acc19fd3054cf20bc3b6
  git apply --cached ../nano-engine.patch
  git write-tree
)
~~~

The result should match the tested tree above. The optional attention patch is separate.

## Server measurements

We used the local HTTP server with automatic expert placement, one active slot, 15 workers, FP8 KV and MTP speculation at four. The limit of 1,048,576 counts the prompt and all generated tokens. The [timings file](measurements.json) gives per-request counts and durations without private text. The prompts were ordinary short questions and writing requests. These are local workloads. The reproducible public fixtures are below.

The client sent 33 editing and command checks and one warm-up before the timed set. It alternated chat and prose, reversing the order within each successive pair. The client supplied no seed. 0 of 20 replies reached the 6,144-token ceiling. All rates include reasoning. The median time to a visible answer covers 20 replies with answer text. Prompts ranged from 44 to 60 tokens.

### From Preview 1 to Preview 2

| Workload | Preview 1 tok/s | Preview 2 tok/s | Change | Mean step, ms | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 491.8 | 501.3 | +1.9% | 4.033 → 3.946 | 1.983 → 1.978 |
| Prose | 550.0 | 558.8 | +1.6% | 4.168 → 4.071 | 2.293 → 2.275 |
| Combined | 528.5 | 538.2 | +1.8% | 4.117 → 4.025 | 2.176 → 2.166 |

[Preview 1](https://github.com/slow4cyl/basalt/commit/74085edc1dbf4ee716975ddc4f1174fd64d7688d) and [Preview 2](https://github.com/slow4cyl/basalt/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8) used the same prompt order and warm-up. The matching Preview 1 run generated 63,759 tokens in 120.639 seconds. Preview 2 generated 67,680 tokens in 125.759 seconds. The older release page reports a separate run on a fresh server. Both profiled runs here used a 1M limit and 712 MiB VRAM reserve. The clients also recorded per-step diagnostic logs for this comparison.

Throughput divides the total generated tokens, including reasoning, by engine decode seconds. Mean step time divides those seconds by the number of verification windows. Tokens per step divides generated tokens by the same count. This includes anchor tokens as well as accepted drafts. A step that verifies faster may still produce fewer tokens. Median time to the first visible answer includes time spent on prior reasoning. It was 5.24 seconds on Preview 1 and 6.55 seconds on Preview 2.

| During these 20 replies | Preview 1 | Preview 2 |
| --- | ---: | ---: |
| First visible chat text, median | 3.49 s | 2.92 s |
| First visible prose text, median | 8.27 s | 8.42 s |
| Reasoning tokens per reply, median | 2,559.5 | 3,160.0 |
| Accepted drafts | 58.3% | 57.8% |
| P99 logged step time | 7.876 ms | 7.613 ms |
| Expert cache hit rate | 95.88% | 95.92% |
| GPU slots at start → end, including temporary copies | 7,637 → 7,676 | 7,589 → 7,676 |
| Mean GPU core clock | 3,157 MHz | 3,158 MHz |
| Mean memory clock reported by driver | 16,801 MHz | 16,801 MHz |
| Mean GPU power | 511.8 W | 521.5 W |

The pooled median is taken over all 20 replies, so it can move differently from either group median. P99 uses the nearest rank over individual logged windows, excluding the first entry of each engine segment so the counts match the API's decode window totals. It sums preparation, verification and postprocessing per window. The mean step time above uses full engine decode time, including any overhead between logged windows. The GPU samples cover the timed set.

We resampled the ten chat pairs and ten prose pairs separately with replacement, keeping each old and new reply together. Across 4,000 resamples (Python seed 41241), the central 95% range was **-0.44% to +4.47%** for pooled throughput and **58.2 to 122.1 µs saved** per step. Each resample divides the summed token counts by the summed decode times, then compares the two rates. The endpoints use nearest rank. The throughput range includes zero, so the measured improvement is sensitive to which prompts we include. It excludes variation across repeated sessions.

This comparison uses one run per revision and different sampled continuations. It cannot separate the change in code from changes in reply length, accepted drafts or the timing of expert promotion. In [measurements.json](measurements.json), `previous_matched` contains the Preview 1 timings and `generation` contains Preview 2. The test records include timing and token counts. The prompts and answer text remain private.

The second panel used fixed seeds and a 1,792-token limit. It is recorded separately. The structured requests allowed 4,096 tokens, and the document questions allowed 3,072.

Both builds received the same seeded requests. The [timing data from Preview 1](https://github.com/slow4cyl/basalt/blob/v0.11.0-nano-mxfp4-5090.1/docs/mistral5-nano-5090/measurements.json) supplies the earlier rates. We verified the two request files have the same SHA-256 digest, `3882febb2e23ac9a0c2b38654a5f4cef11a6a8386ab35d4cf05693fe4a85e8e9`. The input sets are matched, but replies and output lengths can differ.

| Seeded task | Preview 1 tok/s | Preview 2 tok/s | Change |
| --- | ---: | ---: | ---: |
| Chat | 464.77 | 480.13 | +3.3% |
| Prose | 509.08 | 500.31 | −1.7% |
| Chat and prose pooled | 487.66 | 490.57 | +0.6% |
| JSON inventory | 1,017.40 | 1,025.88 | +0.8% |
| Document questions | 561.86 | 542.47 | −3.5% |

### Structured output, documents and tools

| Check | Outcome |
| --- | --- |
| Three JSON inventory requests | All 216 rows correct, 1,025.9 tok/s |
| Three document questions, 16,171 to 128,818 input tokens | All nine facts found, 542.5 tok/s |
| Tool calls | All three passed |
| Document edits and chat switching | All 13 answers correct. The last three returns reused 56,676, 0, 56,676 tokens. The middle return reread the entire prompt after a system-message edit. |

Repetitive JSON tends to yield more accepted drafts than conversational text. The chat and prose averages exclude these tasks.

The server can evict parked conversations to protect host memory. A low reuse count can cause it to reread a long prompt even when the resulting answer is correct.

### Memory during the seeded server checks

| Measurement | MiB |
| --- | ---: |
| Peak observed VRAM in use on the device | 30,916 |
| Lowest observed free VRAM | 1,253 |
| Peak engine process RSS | 37,349.2 |
| Peak container memory, including file cache | 37,520.8 |
| Peak container swap | 0.0 |
| Lowest available host memory | 6,085.0 |

The container recorded 0 out-of-memory events and 0 OOM kills. Device readings include other GPU allocations. The host and device measurements overlap in time and have different scopes.

### Why the automatic and fixed tests differ

The [expert cache change in Preview 1](https://github.com/slow4cyl/basalt/commit/74085edc1dbf4ee716975ddc4f1174fd64d7688d) lets the engine count reclaimable copies against the next prompt’s memory budget during KV growth. The hard VRAM reserve still applies. Preview 2 retains that behavior. The [eight native benchmark runs](upstream.md) compare the complete release with upstream using both default placement and a common fixed set of experts. The fixed benchmark uses 4,147 slots with the upstream profile. The separate greedy and probability checks below compare successive previews at 4,292 frozen slots or on automatic settings, using the fork’s placement profile.

## Reproduce the build comparison

Use two separate source directories, one per helper. In each, set `PACK` to the absolute path of the [tested model](weights.md), then run `./build-nano` or `./build-nano --zen5`. Both commands use Release mode and SM 120. The second sets `BASALT_HOST_TUNE=znver5`. Both leave PGO and BOLT off. The fixed fixtures and automatic placement differ from the 1M HTTP settings.

Run the command below from each build’s source root in portable, Zen 5, Zen 5, portable order. Use a different empty output directory each time. The output includes machine details. Inspect it before sharing.

~~~bash
out=$(mktemp -d)
bin/basalt-bench --engine bin/basalt --model "$PACK" --gpu 0 --spec 4 \
  --seed 1 -t conv,struct,prose --logs "$out" -o json -- \
  --kv fp8 --max-context 65536 --max-running 1 --expert-cache auto \
  --pool-workers 15 > "$out/result.json"
echo "$out/result.json"
~~~

[All four runs](benchmarks.json) include every measured fixture, with two observations per build. Each bar is their arithmetic mean. This sample size cannot establish a small advantage. See the [separate upstream runs](upstream.md) for the 1M comparison.

## Context sweep

Run `python3 docs/mistral5-nano-5090/context.py "$PACK" > context.csv` from the Zen 5 helper checkout. The script reads [the same 1M settings](nano-1m.json), inserts repeated prefill tokens into the chat and prose fixtures and requests up to 256 tokens at temperature zero. The test reuses one warm process in ascending order. Every [CSV row](context.csv) includes input length, actual output length, generation time, accepted and drafted tokens, reused positions and prompt time. The last prompt is 1,047,552 tokens, leaving 1,024 positions. Each length has one sample per task. Repetition can help prediction, and these results do not measure factual recall across a million tokens.

## Numerical checks

### Did the new verification work change probabilities?

Both production builds used the same Heretic pack, native FP8 KV and identical forced histories. The comparison covers all 262,144 normalized FP32 log probabilities at each position. The automatic run covered prompts through 302,977 tokens, the frozen run through 1,043,037. With automatic placement, 1,733 of 1,733 rows matched exactly. With placement frozen, 501 of 501 matched exactly.

| Placement | Rows | Same top token | Mean KLD | Median | p99 | Preview 1 NLL | Preview 2 NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Automatic | 1,733 | 1,733 | 0.000000 | 0 | 0.000000 | 0.97019 | 0.97019 |
| Frozen, 4,292 slots | 501 | 501 | 0.000000 | 0 | 0.000000 | 3.24507 | 3.24507 |

KLD is KL(Preview 1 ∥ Preview 2) in nats. P99 uses nearest rank. Mean negative log likelihood (NLL) measures how much probability the engine assigned to each forced token. Lower is better for that sequence. The [case tables](measurements.json) record top-token matches, exact distribution matches and KLD separately. Forced histories test implementation consistency. They cannot establish identical sampled replies or measure quality against a BF16 model.

### Optional prompt attention comparison

Preview 2 uses native Basalt 0.11.0 FP8 attention. On long prompts, changing the precision of the attention products can change the selected token even when the KV format stays the same. The [Preview 1 diagnostic](https://github.com/slow4cyl/basalt/blob/v0.11.0-nano-mxfp4-5090.1/docs/mistral5-nano-5090/validation.md#optional-prompt-attention-comparison) documents a separate 102-row experiment. The optional patch remains outside both production builds and all performance tests.

To try that arithmetic, download [nano-bf16-attention.patch](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/nano-bf16-attention.patch), place it one level above a clean **release** source tree, then use `git apply --check ../nano-bf16-attention.patch` and `git apply ../nano-bf16-attention.patch` before building. We checked that it applies to this tree. It is optional, outside the measured builds, and does not convert the weights or KV cache to BF16.

### Portability and functional checks

- The previous and current portable builds matched on 768 greedy tokens at fixed placement. The same command below works with the two portable executables.

- The portable build also passed the [verification-head test](../../tests/kernels/mx_vhead_parity.cpp) at the full 262,144 × 3,072 dimensions. The standard test uses 65,536 output rows, which does not select the new narrow rescore path. For the larger case, build the `mx_vhead_parity` target, then run `build-nano-portable/mx_vhead_parity 262144 2 3072` on an RTX 5090.
- The [test output](checks.json) includes all 28 single-GPU cases across two synthetic score distributions. The multi-GPU collective check was skipped on this card. At widths two through four the screening path beat a full projection on the spread inputs and took longer on the flat inputs, where more rows needed exact rescoring. These kernel timings compare two algorithms within Preview 2. They cannot establish a speedup over Preview 1.
- Each public helper passed 23 selected CPU tests and 14 selected GPU tests. The [check list](checks.json) records their names. The ISA audit reported no AVX-512 instructions outside the dispatched functions it inspects. Both variants ran on the same Zen 5 processor. Other CPU families still need hardware coverage.
- The two builds produced the same 768 generated IDs across three greedy fixtures with the expert tier frozen at 4,292. This is a compiler comparison at fixed placement. It cannot guarantee the same sampling after a placement change.
- The pinned and streamed vision paths produced byte-identical planar inputs and encoded rows for one image. This checks encoding only. Both text profiles disable vision.
- Both example configurations served a local HTTP completion. The focused Python suite passed 271 tests and 764 subtests. [The check list](checks.json) includes the suite paths.

To repeat the fixed-placement check, set `PORTABLE` and `ZEN5` to the two source roots and run the following from either checkout.

~~~bash
python3 tools/greedy_identity.py "$PORTABLE/bin/basalt" "$ZEN5/bin/basalt" \
  --model "$PACK" --fixtures data/bench --tokens 256 -- \
  --gpu 0 --spec 4 --kv fp8 --max-context 65536 --max-running 1 \
  --pool-workers 15 --expert-cache 4292 --diag-tier-frozen \
  --ram-reserve-mib 4096 --vram-reserve-mib 512 \
  --expert-profile data/profiles/mistral5-72x512.prof --grammar off
~~~

[All changes](changes.md) · [Per-file diff](files.md) · [Credits](credits.md)
