# What changed in Basalt Nano

[RTX 5090 guide](../mistral5-nano-5090.md) · [Benchmarks](upstream.md) · [Validation](validation.md) · [Credits](credits.md)

The fork starts at [Basalt v0.11.0, `14a54d7236`](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6). The historical R3 comparison uses a newer upstream revision, [`d7f166a2bb`](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2). The table follows the changes since [Preview 2](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8).

| Revision | When it matters | What the engine does |
| --- | --- | --- |
| [R1](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/6f2d1f781e260c20c9c0bd2cb41fc9f32ef361d7) | INT8 cache, up to 65,536 positions | Keeps eligible experts in GPU memory as the cache grows. Fits a third prompt chunk into some two-chunk passes. |
| [R2](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/10389b896bf910bd668ba000ca21605244c4986e) | Long prompt reads | Scores four groups of 32 queries together and shortens the time intermediate results occupy GPU registers. |
| [R3](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) | FP8 cache, 1,048,576 positions | Uses complete groups inside a partial chunk. Saves an extra checkpoint for some plain-text documents. |
| [R4](r4.md) | Streaming, tool calls and long reads on one GPU | Drains queued tokens, preserves tool text and retries, pipelines dense FP8 scoring on the 5090 and checks free memory on reopen. |
| [R5](r5.md) | Copying, tool use and serving | Adapts the number of tokens copied at once, checks tool arguments, isolates cancellations, reports cache hits earlier and recovers from draft graph allocation failures. |
| [R6](r6.md) | Reading long prompts | Batches data transfers for 16 rows at a time, preserves FP32 updates and runs ready experts during the scan. |
| [R9](r9.md) | Image conversations, cache reuse and API timings | Includes local R7 and R8. Builds eligible suffix indexes during prompt reads, reuses image prefixes and parked checkpoints, sizes image workspace to the input and reports generation timing. |

## R1 · Keep resident experts during cache growth

When a request needs more key and value (KV) cache pages, the [memory planner](../../src/models/mistral5/session_state.cpp) can distinguish a reserve limit from an allocation failure. If the pages fit above the hard VRAM floor and all expert transfers have finished, the [expert tier](../../src/core/expert_tier_plan.cpp) can rebuild its placement table while keeping the weights in place. A slot whose expert changes still needs a copy.

For some reads longer than 49,152 rows, the [prompt planner](../../src/models/mistral5/prompt.cpp) reuses space between operations to fit three 4,096-row chunks in a pass. Short tails have separate rules. Both optimizations require automatic placement, a single GPU and slot, and vision off. They are inactive on the 1M FP8 profile.

## R2 · Share keys across adjacent queries

Nano selects 2,048 attention keys for each eligible query. In the 524,288- and 1,048,576-position ranges, [the selector](../../src/models/mistral5/kernels/sdsa.cu) can group four panels of 32 queries around the same keys. Each query retains its own cutoff. If the candidate list overflows or fails to supply enough keys, the selector can repeat the work with a full set of scores.

[The scoring kernel](../../src/models/mistral5/kernels/sdsa_panels.cuh) finishes one group of eight accumulator vectors before starting the second. Ordinary dense scoring still uses the full width. The pinned upstream revision also includes [key filtering](https://github.com/jesdga95/basalt/commit/d79b282da88d4b891a9a76dcb2dc4430de49fa29) and [grouped panels](https://github.com/jesdga95/basalt/commit/5bb7dcc21616e212e8b0c3fd1c89dbdcecfbfa51). The benchmarks compare two complete implementations.

## R3 · Reuse completed work

**Partial chunks.** Past position 524,288, an eligible final chunk may have 2,048 to 4,095 rows. If the row count is not a multiple of 32 and enough scratch space is free, [the attention path](../../src/models/mistral5/session_forward.cpp) sends every complete 32-row panel it can to the selector. The last 1–31 rows keep their original dense calculation.

**Plain-text edits.** Consider a 48,000-token document with a revised paragraph near the end. If the first read completes a natural pass at 32,768 tokens, [Nano can save the running state there](../../src/models/mistral5/session_prompt.cpp). A later request with the same first 32,768 tokens can resume from that point. Editing the opening invalidates that match.

[The server](../../src/program/serve/session_request_read.cpp) requires plain text without turn markers, 45,056–49,152 prompt rows plus the final anchor token, a spare checkpoint, and no competing checkpoint plan. The checkpoint can be evicted. Chat templates, images and user-supplied token IDs follow their existing paths. Upstream’s [optional document checkpoint](https://github.com/jesdga95/basalt/blob/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/docs/models/mistral5.md#L128-L134) has different requirements, including disabled RAM and disk conversation tiers.

## R6 · Reading on one GPU

The [prompt scheduler](../../src/models/mistral5/session_forward.cpp) can start expert work while the [scan](../../src/models/mistral5/kernels/prefill_tp2_ops.cu) processes a block. The two streams use separate memory until their work rejoins. One block stages 16 rows while it processes the previous 16. All 24 heads run on one card. The [R6 report](r6.md) covers the eligibility checks, numerical comparisons and measured times.

## What carries over from Preview 2

- **Placement.** [Expert rankings](../../data/profiles/mistral5-72x512.prof) guide initial placement. [Temporary GPU copies](../../src/models/mistral5/decode_copies.hpp) can return space to the prompt reader. Upstream also [reclaims temporary copies](https://github.com/jesdga95/basalt/commit/4588f4da7bf817cacf25775183fdb0058450290f).
- **Short replies.** The fork schedules [CPU expert notifications](../../src/models/mistral5/session_forward.cpp) at the mixer stream’s priority and [prefetches the next projection](../../src/models/mistral5/kernels/moe_ring.cu) when enough work goes to the CPU. It combines [recurrent block preparation](../../src/models/mistral5/kernels/gdp_window.cuh) for eligible two- to four-row windows.
- **Vocabulary scoring.** The [verification head](../../src/kernels/cuda/mx_vhead.cu) divides rescoring across 680 blocks on a 170-SM GPU such as the RTX 5090, for the supported Nano dimensions and two to four columns.
- **Repetitive output.** With `--spec 4`, the model proposes up to three drafts alongside the current token. [Repeated patterns in the history](../../src/program/serve/slot_window.cpp) can supply longer proposals. The target model checks both kinds, which helps explain why structured output rates differ from conversation.
