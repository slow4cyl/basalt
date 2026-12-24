# Mistral 5 Nano on one RTX 5090

[Build and run](../mistral5-nano-5090.md) · [Weights](weights.md) · [Historical measurements](history.md) · [Contributors and sources](credits.md)

This guide covers **v0.1.2-mistral5-nano-5090**. The main changes since
[v0.1.1](https://github.com/slow4cyl/basalt/releases/tag/v0.1.1-mistral5-nano-5090) affect short follow-ups, switching between documents, memory use
and tool calls. For ordinary chat and prose, the latest local measurements show little change in generation speed.

[Upstream Basalt at a6fe1b60](https://github.com/jesdga95/basalt/commit/a6fe1b60616c838cd158c242befae42fd6df29f6) already runs Nano with MXFP4
routed experts, MXFP8 projections, GPU and RAM placement, sparse attention, multi-token prediction (MTP), suffix lookup, prompt checkpoints and
vision. This preview tunes that engine for one active request on a 32 GiB RTX 5090. It keeps the same pack format and model architecture. Several
optimizations need spare VRAM, pinned host memory and automatic expert placement. They may never run on a peer GPU setup, with file-backed experts
or with several active slots.

| What you do | What to look for |
| --- | --- |
| Ask another question about a long system message | [Which checkpoint survives](#documents-and-chat-switching) and how many prompt tokens the server reuses |
| Paste a few hundred tokens into an open chat | [Short reads](#short-reads) and the number of **new** rows after a cache hit |
| Load a document or run near the context limit | [Large reads](#large-reads), [attention](#sparse-attention) and [memory placement](#loading-and-expert-placement) |
| Reformat records or repeat text | [Target verification](#verification-and-sampling), accepted tokens per window and elapsed time per window |
| Stream function calls | [Buffering, partial calls and retries](#tool-calls-and-streaming) |
| Compare two machines or builds | [CPU dispatch](#cpu-work-and-build-options), expert counts, reserve and [comparison limits](#comparing-results) |

## What changed since v0.1.1

The [source comparison](https://github.com/slow4cyl/basalt/compare/v0.1.1-mistral5-nano-5090...v0.1.2-mistral5-nano-5090) covers two rounds of
integration. The table separates them because the local measurements used successive installations. The rest of this guide describes the combined
engine, including earlier preview work.

| Round | Change | Why it matters |
| --- | --- | --- |
| First | Keep the actual system boundary and an earlier edit point when space permits. A fresh text document can choose that point after an image chat. | A new question can reuse the entire system document after several turns. An edit can still reuse part of it. |
| First | Extend multi-column proposals to the direct greedy request path. Reject ambiguous matches in both paths. | The verifier can check a sequence of fields in one step. The slot server already had a related predictor. |
| First | Order expert-cache initialization before independent fills. | A delayed clear on another stream could overwrite a newly loaded expert. |
| First | Distinguish literal markers from control tokens, validate complete arguments, drop truncated calls and honor single-call grammar requests. | Clients can wait for a complete, parseable call before dispatch. |
| Second | Store older suffix positions only when a key repeats. | Long inputs with many unique keys use less host memory. |
| Second | Allocate dense GPU weights together on 256-byte boundaries. | Less space is lost between allocations. This can change automatic placement. |
| Second | Use two small transfer regions and a shared remainder for eligible reads of up to 1,024 rows. Preserve eligible layer 4 copies for prompt use. | A follow-up can avoid transferring weights already on the GPU. |
| Second | Retry once if a malformed tool call absorbed another control header and there is room to recover. | The client can receive a fresh call without acting on either broken fragment. |

The public source also adds [`./build-nano`](../../build-nano) with optional Zen 5 scheduling. The final-row shortcut, 1,024-token edit checkpoint,
two-part attention scoring, shared CPU loads and narrow cutoff selection shipped in v0.1.1. Earlier adaptive drafting and variable-width
verification carry forward.

## Loading and expert placement

Nano chooses ten of 512 routed experts in each of 28 target layers. A single expert in the measured pack occupies 3,342,336 bytes. Moving all
weights on demand across PCIe would make transfers a large part of a short reply. Basalt gives experts permanent homes and can cache extra copies.
This fork concentrates spare memory on the drafter and early target layers where CPU waits were frequent.

- **Dense weights.** [The loader](../../src/models/mistral5/model.cpp) checks types, dimensions and byte counts before reserving one aligned GPU
  allocation. It assigns each tensor a stable address and queues its original file range. The token embedding remains in mapped host memory. Routed
  experts retain their separate allocation and placement policy.
- **Initialization.** [Expert cache opening](../../src/core/expert_cache.cpp) waits for the default-stream clear to finish when the caller supplies
  no ordering stream. An explicit stream keeps its asynchronous clear. The [regression test](../../tests/core/expert_cache_zero_order_test.cpp)
  covers uniform and mixed slot sizes.
- **Loading from RAM.** [Read completion callbacks](../../src/core/loader.cpp) let registration of a finished host layer overlap later reads.
  [The RAM tier](../../src/core/expert_tier_ram.cpp) checks pinning, layout and alignment before rearranging eligible target weights. The drafter
  retains its original layout. Batched transfers need pinned sources. A separate [Linux memory hint](../../src/platform/memory_advise.cpp) limits
  huge-page advice on aligned allocations when an estimate of available huge pages exists and automatic promotion with deferred compaction is
  active.
- **During generation.** The [expert profile](../../data/profiles/mistral5-72x512.prof) updates the drafter's expert ranking. It is independent of
  compiler profiles. The engine can copy the remaining pinned draft experts to the GPU. [Target copies](../../src/models/mistral5/decode_copies.hpp)
  prioritize routed layers 1, 2, 4 and 0, then selected experts from 3 and 5 based on recent misses. Normal filling begins after a delay of eight
  draft chains and moves up to 48 experts per chain. A completed range can become visible between windows. The captured graph keeps stable table
  addresses.
- **Moving experts.** [The expert tier](../../src/core/expert_tier_lookup.cpp) can read an outgoing expert into RAM while the current verification
  runs. Its replacement waits for that transfer and the last reader of the old weights. [The model](../../src/models/mistral5/experts.cpp) can
  update mappings during drafting. These are temporary copies and may disappear when the prompt or KV cache needs space.

On the measured system the aligned allocation freed **286 MiB** before expert placement. The local installation raised its VRAM reserve from 512 to
798 MiB to keep 5,974 automatic slots. Leaving the old reserve selected 6,061 slots and changed some top choices. This is a machine-specific
example. Check the actual slot count, RAM used by experts and any file spill in your startup log.

## Short reads

Count rows **after prefix reuse**. A 60,000-token conversation with 500 new tokens may use a short-read path. A fresh 60,000-token input uses the
large-read schedule.

1. [Choose windows or chunks](../../src/models/mistral5/session_prompt.cpp). With off-card experts the ordinary cutoff is 320 new rows, or 32 if
   every expert is on the card. Ready draft copies can extend windows to 400 rows within the first 1,024 positions, or 768 with the four priority
   layers ready. A qualifying resumed suffix can use up to 832 rows through position 262,144. Repetition and transfers in progress influence that
   decision. The new staging layout leaves the cutoff in place.
2. **Combine small windows.** An eligible 17–31-row solo tail in the same attention bucket can run in one pass. The matrix kernels pad only unused
   input lanes and store the requested rows. On a final short read the engine can process the last token alongside its predecessors if it fits
   existing KV storage. [Decode](../../src/models/mistral5/session_decode.cpp) checks token and position before consuming the saved row once. It
   still performs output projection and sampling.
3. **Transfer the experts that have work.** Up to 10,240 rows in one eligible chunk ending by position 16,384 can use
   [selective staging](../../src/models/mistral5/prompt.cpp). Some restored suffixes with at most 4,096 rows left also qualify. Early transfers
   begin in profile order during the dense layers. The GPU sorts routes into 512 intervals. The host reads 513 offsets and schedules missing
   nonempty groups. Products for ready weights can start while remaining copies finish.
4. **Share the staging allocation.** On the compatible single-card RAM path through 1,024 rows, each of two alternating banks gets
   [24 private slots](../../src/models/mistral5/prompt_pass.hpp) at the front. The banks share the remaining space for later transfers. The first
   layer can use more space before any competing reader starts. The copy stream waits for both prior readers before writing the shared region,
   including retries. Assigning ranks before building the pointer tables keeps early copies inside their own region. An unsuitable host source
   causes a return to separate staging before any shared address is used.
5. **Reuse completed copies.** A staged prompt can take ownership of completed layers 1 and 2. The short layout can also retain layer 4. For that
   third layer the transfer can be skipped while the usual CPU assignments and late GPU products stay in place. Intervening window work invalidates
   the staging tables. The prompt rebuilds them before reuse. Publishing that extra bank immediately for generation changed three warm top choices
   in development, so this release keeps it for prompt reads only.

For a final eligible read the scheduler can also retain up to 16 transferred experts per eligible layer from layer 6 onward. It requires three or
more occurrences in the last 512 rows and gives extra weight to the last 32. Groups computed on the CPU or retried are excluded. Space pressure can
prevent retention.

## CPU work and build options

**Portable is the default.** The [build helper](../../build-nano) targets the Nano engine and benchmark on Linux x86-64 with an SM 120 GPU.
`./build-nano --zen5` selects GCC scheduling for Zen 5 via `BASALT_HOST_TUNE=znver5` (`-mtune=znver5`). It does not add a global `-march=znver5`.
Use a fresh checkout per build mode. Both write to the same source `bin/` directory, so switching back can reuse the wrong executable. The helper leaves
GCC profile-guided optimization, LLVM BOLT and the Python server environment off. See [host tuning](../../cmake/host_tuning.cmake) and the
[build guide](../building.md#optional-host-optimizations) for compiler training steps.

[Runtime dispatch](../../src/kernels/cpu/expert_layout.cpp) checks processor and operating-system support before the
[AVX-512 prompt kernel](../../src/models/mistral5/prompt_mixed_avx512.cpp) runs. On SM 12.0 with compatible MXFP4 weights, mapped pinned memory and
15 active workers, the CPU can finish small expert groups while the GPU works on other groups. Each pair sends back a 3,072-byte output. The
[planner](../../src/models/mistral5/prompt_cpu_plan.hpp) limits a layer to 120 pairs and requires enough transfers to overlap the worker time. The
usual group limit is two rows. With the specialized layout, measured worker time can raise that limit to four. The CPU reuses vector loads across
four outputs. [Failed groups](../../src/models/mistral5/prompt_host.hpp) return to the GPU with their original destinations.

The separate [MXFP4 sector layout](../../src/kernels/cpu/sectors/down.hpp) requires AVX-512 VNNI and BW at compile time in the relevant host units,
compatible placement, a matching pack and 15 workers. Both helper builds use the standard CPU weight layout. The profiled local build enabled the
sector layout, which lets zero input groups skip entire cache lines. The experimental `BASALT_NANO_EXPERTS` path can change arithmetic and placement
on specialized builds. Leave it unset. The [worker pool](../../src/kernels/cpu/pool.cpp) also has a specific mapping for a matching 16-core, two-L3
topology. It places eight workers on one group and seven plus the coordinating thread on the other. Other topologies retain general scheduling.
Start with automatic worker selection on a different CPU.

On matching hardware the pool splits expert work into smaller pieces to reduce the wait for the last worker. Workers synchronize before consulting a
new group map. After a quiet second, the dispatcher polls at 20 ms intervals until the next window wakes it. This changes idle behavior without
adding a 20 ms wait to every request.

## Large reads

A prompt chunk contains up to 16,384 rows. [Pass planning](../../src/models/mistral5/prompt_pass.hpp) lets several chunks share one transfer of each
layer’s experts while keeping their own positions and residual streams. With the tested 1,048,576-token configuration and enough free space, a solo
text pass can group up to eight chunks of 8,192 rows. Smaller allocations use fewer or narrower chunks. A tail of 80 rows or fewer stays separate.
Joining a longer tail can change the arithmetic used to read it.

- [Input handling](../../serve/models/mistral5.py) joins adjacent text pieces in one pass. The [tokenizer](../../src/program/tokenizer/bpe.cpp) can
  skip literal scans inside plain spans when its markers cannot overlap. [Digit grouping](../../src/program/tokenizer/pretok_cased.cpp) remembers
  where a long number ends. Repetitive chunks of at least 512 rows can reuse fetched embedding rows. A bounded check counts repeats before taking
  that path.
- [Prompt projections](../../src/prefill/mx8_prompt.cu) use 192-row Tensor Memory Accelerator tiles when they save a scheduling wave. Other shapes
  keep the smaller kernel. The [expert products](../../src/prefill/moe_mxfp8.cu) load packed scales directly where possible, use aligned reads on
  suitable inputs and skip empty groups before staging weights. [Route sorting](../../src/kernels/cuda/expert_plan.cu) uses warp prefix sums and an
  eight-warp scatter while preserving input order within each expert.
- [Layer scheduling](../../src/models/mistral5/session_forward.cpp) can run expert work alongside the recurrent scan for eligible chunks of at least
  2,048 rows when the buffers are independent. A checkpoint can split the scan and change stream priority. The last part of a large read can overlap
  [reloading draft weights](../../src/models/mistral5/prompt_refill.hpp). Reuse requires the same pinned sources and a matching map.
- The [server](../../serve/server.py) prepares tokenizer and template objects during eager model loading. Their normal lazy initialization
  still handles concurrent first use and retries after failure.
- In an eligible first read of at least 524,288 tokens, [prompt processing](../../src/models/mistral5/session_prompt.cpp) can use the far end of
  private, already allocated KV storage for an extra set of streams. This needs full 4,096-row chunks and an untouched gap of at least one more
  chunk. It leaves the first checkpoint in place and stops borrowing before the prompt reaches that memory. Restored and shared prefixes bypass this
  optimization.
- If KV growth runs short of VRAM, [the session](../../src/models/mistral5/kv_ensure.hpp) can release optional copies and prompt space and retry.
  The separate VRAM reserve remains in force. A later read may use smaller chunks or fall back to windows. FP8 and INT8 KV use the same number of
  bytes for this model. Changing between them changes arithmetic.

## Sparse attention

With up to 2,048 visible positions all keys fit, so the engine can omit unused index queries and keep the keys for later. Beyond that the indexer
scores visible keys and selects up to 2,048 per query. A cutoff helps decide which scores need sorting. It does **not** limit attention to the
sample used to estimate the cutoff.

- [Scoring](../../src/models/mistral5/kernels/sdsa.cu) packs eligible queries in the order the GPU consumes them. Adjacent heads share work. A
  128-key prompt panel is scored in two groups of 64 to keep fewer accumulators live. Aligned loads bring in the next panel while the current one
  runs.
- For long prompt groups the GPU can estimate a cutoff from 8,192 positions per query, then check **every visible key**. Eligible groups of 128
  queries enter this path above 262,144 keys. Groups of 32 can enter above 524,288. A shortage or overflow of candidates sends the affected work
  back to full selection.
- For one to four verification rows in the 32K, 64K and 128K buckets, the GPU combines cutoff selection with collecting candidates. Larger lists can
  use a parallel retry. Other long rows use range counts to keep possible winners before merging.
  [Selection and merging](../../src/models/mistral5/kernels/sdsa_topk.cuh) compare the original scores and break ties by position. Buckets round the
  active key range up, so a 50,000-token input can use the 64K kernel. See the
  [ordered-key tests](../../src/models/mistral5/kernels/sdsa_parity.cpp).

## GPU work during generation

- [Routing](../../src/kernels/cuda/router.cu) specializes top-ten selection. Independent weights can load before the activations are ready.
  [Expert dispatch](../../src/models/mistral5/kernels/moe_ring.cu) can combine route handling with latent quantization and signal the CPU while the
  mixer proceeds. Early reads of the next projection need enough host work to cover them. At width two that means at least two CPU pairs, at widths
  three and four at least three, on the 768-wide solo path.
- [MXFP4 products](../../src/kernels/cuda/mxfp4_expert_staged.cuh) share activations and stage weight reads.
  [Resident weights](../../src/kernels/cuda/mxfp4_resident.cuh) can use a layout arranged for skipping zero groups. The loader changes the in-memory
  representation of eligible target layers. The model file stays intact. [Narrow MXFP4 dispatch](../../src/kernels/cuda/iq_kernels.cu)
  can divide an up projection between two half-warps and pair down-projection lookups for one to three rows.
- [MXFP8 products](../../src/kernels/cuda/native_mmvq_mx.cu) can group weights for 32 outputs of the same input in a 32-byte read. In the four dense
  and 28 shared down projections, a one-to-four-row window can skip that read if every row has zero there. Prompt kernels can consume the same
  layout. Eligible one- and two-row up projections also compute and quantize the capped
  squared ReLU. Wider steps keep separate operations.
- [DeltaProduct preparation](../../src/models/mistral5/kernels/gdp_window.cuh) combines a projection and convolution setup for two to four rows. The
  [recurrent scan](../../src/models/mistral5/kernels/ops.cu) uses four warps for those cases. At the other end of the range, 32-row products repack
  quantized activations once in existing scratch. The 17–31-row variant bounds the final tile.
- For 3,072-input, 512-output index and key projections through four rows, the GPU can use 64 blocks in place of 32 to occupy more of the card.
  [Normalization kernels](../../src/kernels/cuda/row_norm.cu) can produce two normalized outputs from the same input or combine a residual sum
  and normalization. [Session scratch](../../src/models/mistral5/session.cpp) reuses the single-session score area for output logits.
  A partial commit of a wide window can reconstruct recurrent inputs from saved rows.

## Verification and sampling

`--spec 4` gives a normal step one anchor and up to three MTP proposals. **32 positions** means one anchor plus as many as 31 history-derived
proposals. It does not ask MTP to predict 31 tokens. The target model checks the proposed continuation and keeps the accepted prefix. A disagreement
discards the unused tail. Context, output budget and request constraints still limit the window.

- [The draft policy](../../src/spec/draft_policy.cpp) combines measured cost with estimated acceptance. A small preference for the last measured
  width avoids switching on timing noise. The [drafter](../../src/models/mistral5/session_mtp.cpp) can reuse a verified key, end an unpromising
  chain early and skip redundant work when lookup can supply the continuation. Unused vocabulary rows are masked after a prompt reset so stale
  entries do not affect confidence.
- [Suffix lookup](../../src/spec/suffix_drafter.cpp) stores the newest occurrence inline and allocates older positions only on repetition. At
  1,043,037 input tokens the local Nano index fell from 104.00 to 40.44 MiB. These figures describe one CPU data structure. Total host memory also
  includes expert weights, checkpoints, pinned transfer buffers and any parked conversations.
- [The slot server](../../src/program/serve/slot_window.cpp) can extend a confident neural prefix with a history match. It checks agreement across
  recent occurrences, recognizes repeated records and proposes short numeric sequences or edits. These predictions only select tokens for
  verification. A reasoning-budget stop can shorten an eligible in-flight window and keep exactly the prefix needed to start the answer.
- [Column prediction](../../src/program/serve/fields.hpp) compares three consistent output records with consecutive lines in the last 4,096 input
  tokens. For example, it can recognize a reply that swaps two columns and adds punctuation. A second matching run or an ambiguous variable column
  cancels the proposal. The [direct greedy path](../../src/program/serve/session_request.cpp) requires at least 24 generated tokens and agreement
  with any first neural proposal. A grammar, image, forced scoring or log probabilities disables this shortcut. It is a bounded text heuristic, so
  many tables will simply use ordinary decoding.
- For eligible unseeded sampling the [proposal code](../../src/models/mistral5/proposal.hpp) draws from up to four rescored alternatives. The
  verifier uses rejection sampling and a residual draw against the requested target distribution. The supported range includes temperature 0.5–1,
  top-p 0.85–1, min-p 0–0.02 and top-k 8–64, or uncapped top-k with a nucleus or probability floor. A fixed seed, greedy mode, penalties, masks, log
  probabilities and additional filters can disable this path.
- [Output filtering](../../src/kernels/cuda/mx_head_bound.cuh) is optional. `BASALT_NANO_HEAD=1` requests it on compatible single-slot SM 12.0 packs
  with MTP and sufficient scratch. Check the log for `output head: in-place filter with native verification`. Bounds eliminate unlikely candidates,
  then the original MXFP8 codes score survivors. Eligible cases include greedy, simple top-k up to 40 and uncapped top-k with top-p 1 and min-p at
  least 0.005. [Layout selection](../../src/models/mistral5/output_windows.hpp) accounts for the cost of changing layouts. Full projection remains
  available for diagnostics and retries.
- Separately, the [compact sampler](../../src/kernels/cuda/sampler_compact.cuh) can sum probability mass over all 262,144 logits and sort at most
  1,024 candidates for uncapped nucleus sampling. An uncertain cutoff or overflow returns to the ordinary sampler with the same logits and random
  counter.

## Documents and chat switching

A Nano checkpoint holds recurrent state at a known token boundary. A later request can resume there only after the server verifies the prefix.
Similar wording, equal lengths and a matching last line are insufficient. The [checkpoint planner](../../src/program/serve/prompt_parts.hpp) looks
for useful positions without changing the configured budget.

| Input pattern | Potential reuse |
| --- | --- |
| Same system document, new question | Pin the complete system boundary. Keep the latest earlier text checkpoint as an edit point when space permits. |
| Short document with a final instruction | A complete line after at least 640 tokens can provide a reuse point. An eligible first message of 2,048–4,095 tokens can add a checkpoint at 1,024 with at least six entries and enough spare capacity. |
| Document of 8,192–49,152 tokens | Keep an aligned midpoint when the question split and available space allow it. A growing document can capture a final line inside a pass. |
| More than 262,144 tokens | For eligible documents with a separate question, capture a pass boundary at 32,768–81,920 tokens and later points near the end. With space beyond six states, keep up to three extra pass boundaries while the document is active. |

[Request processing](../../src/program/serve/session_request_read.cpp) copies snapshots out of idle window scratch before reuse.
[Eviction](../../include/basalt/program/conv_cache.hpp) gives the marked system boundary priority over an earlier, shorter checkpoint. New text-only
documents can choose their own edit points even when the outgoing chat used images. An early edit can still require a complete reread.

[Parked conversations](../../include/basalt/core/conversation_cache.hpp) can share immutable RAM prefixes in 16 MiB segments and a validated part of
the last segment. A small extension can retain the old prefix if the extra private portion fits both 64 MiB and one eighth of the shared size. The
cache charges unused capacity and private state. The last matching row stays private where the next MTP key depends on its successor.
[Restoration](../../src/models/mistral5/session_state.cpp) orders copies on the same stream as later writes. A switch can prepare fresh host pages
while the GPU copies the preceding segment.

After capture, [checkpoint handoff](../../src/program/serve/park_checkpoints.hpp) moves eligible RAM-only states the active branch would discard.
States needed by the live branch stay available. A refused save returns the moved states. Temporary pass checkpoints stay out of the parked copy. A
cache limit counts eligible entries and bytes separately. A long conversation may exceed the byte budget on its own.

## Tool calls and streaming

The [Nano parser](../../serve/models/mistral5.py) distinguishes control tokens from the same characters inside ordinary text. It buffers a call
until its arguments form a complete JSON object. In a stream the start and arguments can therefore arrive together. A quoted marker in code remains
text. A token cap drops an incomplete call. Invalid arguments at an ordinary stop may appear as text.

The [service](../../serve/service.py) allows **one retry** when a real call header has been swallowed inside another call's arguments. That can
happen when the model misses a closing quote. The retry needs declared tools, a normal end to the pass, no previously emitted valid call and enough
remaining budget for the correction plus [at least 64 tokens](../../serve/markup.py). Forced calls, custom stop sequences, cancellation or a cap can
prevent recovery. The service withholds rejected fragments and their [log probabilities](../../serve/api/logprobs.py) on retry. The model may
mention the attempt in reasoning. The server generates a replacement response. The client remains responsible for authorizing and running tools.

With grammar enabled, [Messages](../../serve/handler_chat.py) honors `tool_choice.disable_parallel_tool_use` set to true, corresponding to
`parallel_tool_calls` set to false in Chat Completions. While output is buffered, a streaming client may receive a
[Messages ping](../../serve/api/anthropic.py) or an [empty Chat Completions delta](../../serve/api/openai.py). Treat these as keepalives.

## Images

[Dynamic vision](../models/mistral5.md#vision) normally pins about 3.1 GiB of encoder weights in RAM. `--vision dynamic --vision-stream` reads them
one layer at a time from a pack with vision, using about 0.2 GiB of host staging. Each new encode must read the weights again.
[Vision loading](../../src/models/mistral5/vision.cpp) checks available space after dropping optional expert copies. Grouped streaming and mixed
image/text reads are experimental single-slot paths. Keep their switches unset for the ordinary text configuration. A request with images bypasses
several of the text-only staging and checkpoint decisions above.

## Comparing results

[Server accounting](../../serve/service_finish.py) combines passes, including a transition from reasoning to the visible answer. Generation rate
includes reasoning tokens. Time to the first streamed token can differ from time to the first visible answer. Check both accepted tokens per window
and elapsed time per window. A fast verification pass may still produce fewer tokens per second if it accepts fewer drafts. The console can truncate
position statistics after 16. [#3971](https://github.com/jesdga95/basalt/pull/3971) covers that reporting issue separately.

Keep the pack, input IDs, KV format, placement and sampling settings fixed for a replay. A fixed seed can change draft eligibility. Prompt chunks
use different activation rounding from decode windows, and CPU and GPU reductions can differ. Even two runs of the same executable can follow
different paths. The [public checks](../mistral5-nano-5090.md) and [historical measurements](history.md) cover different builds. The historical
installations used machine-specific compiler flags, local profiles and reserve settings. Neither a byte match on selected positions nor a single
timed reply establishes general model quality or speed.
