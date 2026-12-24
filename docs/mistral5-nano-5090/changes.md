# What this Nano build changes in Basalt 0.11.0

[Build and results](../mistral5-nano-5090.md) · [Tested model](weights.md) · [Contributors](credits.md) · [Validation](validation.md)

The starting point is the [official v0.11.0 tag](https://github.com/jesdga95/basalt/releases/tag/v0.11.0), commit `14a54d7236`. Basalt already runs Nano, including the MXFP4 experts, MXFP8 projections, multi-token prediction (MTP), dynamic vision and the two-stage verification head. The optional host build switches also ship upstream. This fork builds on those features for one active request on one RTX 5090.

For an exact comparison, [download the patch](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/nano-engine.patch) or inspect the [changed files](files.md). The patch includes tests and the execution profile. The release adds this guide, charts and measurements after the tested engine commit. [See the paired runs against upstream](upstream.md) with automatic and fixed expert placement.

## What changed since Preview 1

[Preview 2](https://github.com/slow4cyl/basalt/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8) changes six files. It targets the small verification windows common in chat and prose. The engine checks the workload before choosing each path.

- **Notify CPU workers earlier.** During CUDA graph capture, [the deferred notification for RAM experts](../../src/models/mistral5/session_forward.cpp) inherits the mixer stream’s priority. This keeps GPU work from delaying the CPU start on eligible two- to four-row windows. The code reads the priority from the active stream.
- **Read the next projection only when useful.** On the single-card Nano path, [the expert merge kernel](../../src/models/mistral5/kernels/moe_ring.cu) starts prefetching the next matrix into L2 when at least two routed pairs miss at width two, or three pairs at widths three and four. The intent is to avoid competing for memory bandwidth on a short CPU wait.
- **Combine preparation for the recurrent block.** One [gated DeltaProduct kernel](../../src/models/mistral5/kernels/gdp_window.cuh) prepares the small projection and convolution for eligible two- to four-row windows. This requires the expected dimensions and alignment, a single slot and no peer device. Other shapes use the existing preparation path.
- **Distribute vocabulary scoring across the GPU.** The [MXFP8 verification head](../../src/kernels/cuda/mx_vhead.cu) spreads surviving rows over 680 blocks and uses the existing rescore calculation. This path requires a 170-SM GPU and the expected 3,072 by 262,144 geometry, with two to four columns and no column offset table. The ordinary launch remains available elsewhere.

The [validation report](validation.md) separates time per verification step from tokens per second. A faster step can produce fewer accepted drafts. The [comparison with upstream](upstream.md) measures the whole preview, including changes from Preview 1.

## Where time goes

| Workload | What the engine tries to save | How to check |
| --- | --- | --- |
| Small follow-up | Copying every expert for a few hundred new tokens | Compare **new** prompt rows after prefix reuse, and the prompt staging log. |
| A question about a long document | Reading the document again after an edit or chat switch | Check the reused prefix and prompt time together. |
| Repeated records | Running a fresh target pass for each predictable token | Count accepted drafts and the time per verification window. |
| Long free-form answers | Waiting for RAM experts and repeatedly moving small activation rows | Measure generated tokens per second separately from prompt time. |
| Opening an image | Keeping the entire image encoder pinned while idle | Compare host memory between pinned and streamed modes. |

## Model loading and placement

- When the [KV cache grows](../../src/models/mistral5/session_state.cpp), the single-request path counts temporary decode copies toward the next prompt’s workspace. These copies can be released when the prompt needs the space. Previously, reserving that memory a second time could force the engine to repeatedly reload gigabytes of experts during one answer. This change preserves the hard VRAM floor and excludes permanent expert homes and retained prompt layers. Real memory pressure can still cause eviction.

- [The loader](../../src/models/mistral5/model.cpp) places dense weights on 256-byte boundaries in a single device allocation. Individual matrices still have their own shapes, file offsets and addresses. The [memory planner](../../src/models/mistral5/memory_plan.cpp) uses the same sizing function. The token embedding and routed experts use separate storage.
- [Expert initialization](../../src/core/expert_cache.cpp) ensures a delayed clear cannot overwrite a later copy on another stream. The [ordering test](../../tests/core/expert_cache_zero_order_test.cpp) exercises the loading boundary.
- [The RAM tier](../../src/core/expert_tier_ram.cpp) can start registering completed host ranges while later weights are still loading. A batched transfer needs a page-locked source. [Lookups](../../src/core/expert_tier_lookup.cpp) and [the placement profile](../../data/profiles/mistral5-72x512.prof) govern which weights can run locally.
- Each target layer in the measured pack routes ten of 512 experts. [Temporary GPU copies](../../src/models/mistral5/decode_copies.hpp) favor the drafter and early target layers. These copies are distinct from permanent GPU homes. The prompt reader can return them to make room for a large input. A larger context limit or a larger reserve can reduce expert residency.

## Reading the prompt

[The prompt policy](../../src/models/mistral5/prompt_pass.hpp) considers the number of new rows, their absolute positions, whether this is a resumed suffix and which copies are ready. A small text request may run in decode windows. For a repeated input, gathering selected experts once can cost less than serving each window separately.

For eligible reads of up to 1,024 new rows, [the staging buffers](../../src/models/mistral5/prompt.cpp) give each of two alternating banks a private prefix and share the remaining space. The next layer can start copying its prefix while the current one computes. Shared storage waits for both readers. If the pinned ranges, shape or memory budget do not fit, the full staging layout or ordinary windows remain available. An additional layer 4 bank is available to the prompt reader only. It never expands the set of permanent decode homes.

[CPU assistance](../../src/models/mistral5/prompt_host.hpp) assigns selected prompt rows to host workers while the GPU handles other experts. [Activation thresholds](../../src/models/mistral5/kernels/prompt_cuts.cu) and [the CPU product](../../src/models/mistral5/prompt_mixed_avx512.cpp) share a quantization boundary. The specialist code lives in its own compilation unit, guarded by CPU feature detection. Ineligible work stays on the normal path.

On longer reads, the engine budgets [multiple chunks per pass](../../src/models/mistral5/session_prompt.cpp) against the expert tier’s memory floor. Reusing a layer’s staged weights across chunks reduces repeat transfers. [GDP prompt kernels](../../src/models/mistral5/kernels/gdp_prompt.cuh), [packed expert products](../../src/prefill/moe_mxfp8.cu) and [stream operations](../../src/models/mistral5/kernels/streams.cu) address different parts of prompt computation.

## Attention and verification

[The sparse index](../../src/models/mistral5/kernels/sdsa_index.cuh) scores candidates and [panel kernels](../../src/models/mistral5/kernels/sdsa_panels.cuh) divide long reads into smaller units. [Top-K selection](../../src/models/mistral5/kernels/sdsa_topk.cuh) uses a sampled cutoff only where the candidate set can be verified. [The sampled path](../../src/models/mistral5/kernels/sdsa_sampled.cuh) includes the synchronization fix for rows exactly at the cutoff. The parity suite includes ties and repeated launches.

`--spec 4` means the current token and up to three MTP drafts. A separate [history path](../../src/program/serve/slot_window.cpp) can propose longer repeated sequences, including [regular fields in records](../../src/program/serve/fields.hpp). Every proposal needs target verification. A 32-position window is a maximum for eligible history matches, not 32 neural draft tokens per step.

- [The width controller](../../src/program/serve/wide_verify.hpp) limits long windows to 16 under memory pressure. A full window that takes more than 1.5 times its running time estimate with host experts triggers a temporary reduction. If a longer window cannot back the next KV page, the server retries at the original width.
- [The suffix index](../../src/spec/suffix_drafter.cpp) allocates earlier positions only on a repeated key. Unique keys need less space. Savings depend on the input.
- [Sparse proposals](../../src/models/mistral5/proposal.hpp) are restricted to eligible unseeded sampling configurations. They alter draft choices. The target sampler still applies the requested filters. Seeded and unsupported requests use the ordinary path.
- [The 0.11 verification head](../../src/models/mistral5/session_decode.cpp) screens likely output rows when safe and can use the full vocabulary when needed. This build includes [the zero-step and rank fixes](../../include/basalt/kernels/head_proxy.cuh). There is no user switch needed to enable the head. [Compact sampling](../../src/kernels/cuda/sampler_compact.cuh) includes a retry path when its bounded candidate list cannot serve a row.

## Reuse, tools and vision

[Prompt boundaries](../../src/program/serve/prompt_parts.hpp) protect the full system prefix during checkpoint rotation. An earlier edit point can coexist with it. [Parking a conversation](../../src/program/serve/park_checkpoints.hpp) can transfer ownership of eligible buffers within the cache budget. Split or partially used objects keep the copy path. The cache still requires matching tokens. Rewording the start of a document can invalidate most of the saved work.

The [Nano dialect](../../serve/models/mistral5.py) distinguishes literal text from control tokens. [The server](../../serve/service.py) can retry once if a malformed tool call swallowed another call header and no valid call survived. A forced call, stop strings or too little generation room can preclude recovery. The [Messages API](../../serve/api/grammar.py) also honors requests to disable parallel tool use.

Dynamic vision normally pins its encoder weights in host memory. With a vision-capable pack, `--vision dynamic --vision-stream` reads the weights from the open file through transient staging. Each new encode needs those reads again. [The encoder](../../src/models/mistral5/vision.cpp) preserves the 0.11 image grid. Text measurements use vision off. The preview leaves out the experimental grouped-image and interleaved-image shortcuts.

## Build policy

`./build-nano` targets the upstream x86-64 CPU baseline and SM 120. `./build-nano --zen5` sets `BASALT_HOST_TUNE=znver5`. Both helpers leave GCC profiling and LLVM BOLT disabled. See [the three independent CMake settings](../building.md#optional-host-optimizations) to train a machine-specific build. Use separate source directories when comparing builds because both write to `bin/`. The [ISA audit](../../tools/check_isa_isolation.py) checks isolation of specialized functions. It cannot substitute for testing on a second processor family.
