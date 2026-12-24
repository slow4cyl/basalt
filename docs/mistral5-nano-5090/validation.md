# How we tested Mistral 5 Nano on Basalt 0.11.0

[Release guide](../mistral5-nano-5090.md) · [Model and conversion](weights.md) · [Measurements](measurements.json) · [Checks](checks.json) · [Chart sources](figures.md)

## Which build produced each number?

| Question | Build and test |
| --- | --- |
| How quickly did this system answer? | Locally profiled server, [1M settings](nano-1m.json), 10 chat and 10 prose requests. |
| What did the Zen 5 option change? | Two public helper builds at 64K on the same CPU. Four complete benchmark runs in alternating order with the middle build repeated. |
| How fast is generation after a long prompt? | Zen 5 helper, 18 runs on a warm 1M engine. |
| Did the builds produce the same tokens? | Matched, fixed expert placement, greedy decoding on the two public builds. |
| Did the probability distribution change? | Forced tokens on the previous local installation and on the profiled release with the same Heretic weights. |

All measurements used one GeForce RTX 5090. Tests ran one at a time. The profiled executable used GCC 16.2.1, CUDA 13.5, SM 120, `-O3 -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno` on the main host path, GCC profile training and LLVM BOLT. The [host build guide](../building.md#optional-host-optimizations) describes the independent options. Do not copy these CPU instruction flags to an unknown machine. The public helpers leave runtime instruction detection in place. The release contains no binary, trained profiles from this host or model weights.

### Source identity

- Upstream [v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) · `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`
- Tested [engine](https://github.com/slow4cyl/basalt/commit/74085edc1dbf4ee716975ddc4f1174fd64d7688d) · `74085edc1dbf4ee716975ddc4f1174fd64d7688d`
- Tested Git tree · `f714d7769797a7117d9e340884ba220d826e3446`
- Profiled executable SHA-256 · `78b98fb0097c2f20b6b8d35dcbd367b405067a49cbb8316d44415090995544fe`

The release commit adds documentation, example settings, figures, chart scripts and result data. To verify the engine independently, run the following in a clean checkout of the upstream repository at `14a54d7236` with the [engine patch](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/nano-engine.patch) one directory above it. This uses a temporary Git index so the checkout stays unchanged.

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

The test alternated chat and prose prompts, reversing the order in each successive pair, after one excluded warm-up. No seed was set. Each reply had a 6,144-token ceiling. 0 of the 20 replies reached it. All rates count reasoning. Median answer latency uses the 20 replies with visible answer text. Prompts ranged from 44 to 60 tokens.

For each workload, generation speed equals total generated tokens divided by cumulative decode seconds. Reasoning tokens count. Input processing and network time do not. Visible-answer time includes waiting for reasoning to end. Draft acceptance divides accepted draft tokens by proposed draft tokens. A high token rate can coincide with a long wait for the first visible word.

On the same 20 prompts and 6,144-token limit, the current server delivered **515.0 tok/s** pooled across all replies. The previous local installation delivered 556.3 tok/s. The new figure is 7.4% lower. Both panels finished without hitting the output limit, but the samples differed in length and content. The two installations used the same weights, FP8 KV and four-position MTP setting. The VRAM reserve moved from 798 MiB to 712 MiB. Each retained 163 permanent GPU homes per target layer, but temporary copy policies and expert accounting changed. The previous process had already handled tool and editing requests before the warm-up. The current process started fresh. These differences prevent attributing the timing gap to a particular kernel or setting.

The second panel used fixed seeds and a 1,792-token limit. It is recorded separately. The structured requests allowed 4,096 tokens, and the document questions allowed 3,072.

### Structured output, documents and tools

| Check | Outcome |
| --- | --- |
| Three JSON inventory requests | All 216 rows correct, 1,017.4 tok/s |
| Three document questions, 16,171 to 128,818 input tokens | All nine facts found, 561.9 tok/s |
| Tool calls | All three passed |
| Document edits and chat switching | All 13 answers correct. The last three returns reused 56,676, 0, 56,676 positions. The middle return reread 32,768 positions the prior installation had reused. |

Repetitive JSON tends to yield more accepted drafts than conversational text. The chat and prose averages exclude these tasks.

The last three cache returns reused 56,676 / 0 / 56,676 positions, compared with 56,676 / 32,768 / 56,676 on the earlier installation. Parked conversations can be evicted when the server needs to preserve free host memory.

### Memory during the seeded server checks

| Measurement | MiB |
| --- | ---: |
| Peak observed VRAM in use on the device | 31,042 |
| Lowest observed free VRAM | 1,127 |
| Peak engine process RSS | 37,589.2 |
| Peak container memory, including file cache | 37,758.6 |
| Peak container swap | 0.0 |
| Lowest available host memory | 5,968.3 |

The container recorded 0 out-of-memory events and 0 OOM kills. Device readings include other GPU allocations. The host and device measurements overlap in time and have different scopes.

### Keeping experts resident during long replies

On the first 0.11.0 integration, growing the KV cache could trigger repeated releases and reloads of the same expert copies. The [fix](https://github.com/slow4cyl/basalt/commit/74085edc1dbf4ee716975ddc4f1174fd64d7688d) lets those temporary copies count toward future prompt workspace without lowering the hard memory reserve. The same 20 unseeded requests plus warm-up logged 223 draft and 222 full routed copy messages before the fix, compared with 1 draft and 0 full routed copy messages after it. The second draft status line on the release recorded reuse of an existing allocation. It is excluded from the load count. These logs cannot tell us how many bytes crossed PCIe.

We also repeated the 20 **seeded** chat and prose requests on both 0.11.0 builds. The numbers below compare two revisions of this fork.

| Metric | Released build | First integration |
| --- | ---: | ---: |
| Expert reload pairs after warm-up | 0 | 92 |
| Mean verification time per window | 3.9620 ms | 4.2945 ms |
| Generated tokens per window | 1.9321 | 1.8431 |
| Pooled generation speed | 487.66 tok/s | 429.18 tok/s |
| Replies reaching the output limit | 4 | 3 |

Pooled throughput increased by 13.6% on these inputs. No two corresponding visible answers were byte-identical. Placement can affect rounding and sampled continuations. Less time per verification window and more generated tokens per window both contributed to the observed rate. These runs do not isolate a fixed-output speedup.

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

[All four runs](benchmarks.json) include every measured fixture, with two observations per build. Each bar is their arithmetic mean. This sample size cannot establish a small advantage. For the separate [comparison with unmodified upstream](upstream.md), both sides used the portable configuration with a 1M limit.

## Context sweep

Run `python3 docs/mistral5-nano-5090/context.py "$PACK" > context.csv` from the Zen 5 helper checkout. The script reads [the same 1M settings](nano-1m.json), inserts repeated prefill tokens into the chat and prose fixtures and requests up to 256 tokens at temperature zero. The test reuses one warm process in ascending order. Every [CSV row](context.csv) includes input length, actual output length, generation time, accepted and drafted tokens, reused positions and prompt time. The last prompt is 1,047,552 tokens, leaving 1,024 positions. Each length has one sample per task. Repetition can help prediction, and these results do not measure factual recall across a million tokens.

## Numerical checks

### Did the final cache fix affect the probabilities?

We compared the first 0.11.0 integration with the released 0.11.0 engine on identical forced positions. With the expert tier frozen, 501 of 501 complete distributions matched exactly (mean KLD 0 nats). With automatic placement, 1,733 of 1,733 distributions matched exactly and 1,733 had the same most likely next token (mean KLD 0 nats). These tests force the token history. They do not guarantee identical sampled replies.

### How does the release compare with the previous local installation?

Both engines in this comparison used the same Heretic pack. For each position we forced the same prefix and compared all 262,144 normalized FP32 log probabilities. KLD is KL(previous local engine ∥ this release) in nats. The 99th percentile uses nearest rank. Top token counts exact agreement on the most likely token. Mean negative log likelihood (NLL) measures how much probability each engine assigned to the forced tokens. Lower is better for that sequence.

| Expert placement | Rows | Same top token | Mean KLD | Median | p99 | Previous NLL | Release NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Automatic | 1,733 | 1,601 | 0.194502 | 6.35619e-07 | 4.777681 | 0.96334 | 0.97019 |
| Frozen, 4,292 slots | 501 | 385 | 0.647080 | 0.0286785 | 7.598660 | 3.24848 | 3.24507 |

The five automatic-placement read cases from 23,720 through 131,045 prompt tokens accounted for 118 top-token differences in 264 rows. [Per-case results](measurements.json) separate these from shorter inputs. The two panels use different sets of forced positions. Neither is a BF16 reference, a broad intelligence benchmark or a comparison against stock Mistral weights.

### Optional prompt attention comparison

The release uses native Basalt 0.11.0 FP8 attention. In a separate diagnostic on the [initial integration](https://github.com/slow4cyl/basalt/commit/6aadcbcdd04729a8b6e921d0a68786ab7c04c78c), before the final expert-memory fix, native FP8 matched 56 of 102 reference top tokens on two inputs of 23,720 and 32,743 tokens. Mean KLD was 1.483422 nats. Computing the selected attention products in BF16 while keeping the FP8 cache reproduced all 102 distributions with KLD zero. That is a narrow comparison against the previous local arithmetic. It does not demonstrate that either path gives better answers.

To try that arithmetic, download [nano-bf16-attention.patch](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/nano-bf16-attention.patch), place it one level above a clean **release** source tree, then use `git apply --check ../nano-bf16-attention.patch` and `git apply ../nano-bf16-attention.patch` before building. We checked that it applies to this tree. It is optional, outside the measured builds, and does not convert the weights or KV cache to BF16.

### Portability and functional checks

- Each public helper passed 23 selected CPU tests and 14 selected GPU tests. The [check list](checks.json) records their names. The ISA audit reported no AVX-512 instructions outside the dispatched functions it inspects. Both variants ran on the same Zen 5 processor. Other CPU families still need hardware coverage.
- The two builds produced the same 768 generated IDs across three greedy fixtures with the expert tier frozen at 4,292. This is a compiler comparison at fixed placement. It cannot guarantee the same sampling after a placement change.
- The pinned and streamed vision paths produced byte-identical planar inputs and encoded rows for one image. This checks encoding, not answer quality. Both text profiles disable vision.
- Both example configurations served a local HTTP completion. The focused Python suite passed 139 tests and 408 subtests.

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
