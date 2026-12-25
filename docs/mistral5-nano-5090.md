![Basalt Nano Christmas Edition. An alpine railway winds through a snowy village on a graphics card. Zen 5 and RTX 5090.](mistral5-nano-5090/images/christmas.png)

# Basalt Nano · Christmas Edition

Merry Christmas! This is my single-card [Basalt](https://github.com/jesdga95/basalt) fork for **Mistral 5 Nano, AMD Zen 5 and the RTX 5090**. It includes a Linux build helper, two local server profiles, and the results of running the same workloads on both engines.

[**Source archive**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/basalt-zen5-5090-nano-0.11.0.6.tar.gz) · [**Model weights**](mistral5-nano-5090/weights.md) · [64K config](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-64k.json) · [1M config](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-1m.json) · [Checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/SHA256SUMS)

[Setup](mistral5-nano-5090/setup.md) · [Engine changes](mistral5-nano-5090/changes.md) · [Benchmarks](mistral5-nano-5090/upstream.md) · [Server tests](mistral5-nano-5090/serving.md) · [Credits and licenses](mistral5-nano-5090/credits.md)

**[Christmas update · R6](mistral5-nano-5090/r6.md)** reads long documents faster. On one RTX 5090 at 600 W, a 65,507-token input went from **2.672 to 2.599 seconds** versus R5, a **2.8%** increase in prompt throughput. On a 262,145-token input, R6 saved 0.27 seconds in one comparison. R5 and R6 returned matching scores on all 320 full-vocabulary checks. [Speed and accuracy](mistral5-nano-5090/r6.md#results) · [Contributors](mistral5-nano-5090/credits.md#christmas-update--r6)

**[Christmas update · R5](mistral5-nano-5090/r5.md)** brings adaptive copying, tool validation, reliable cancellation, earlier cache reporting and a fallback when the draft graph cannot allocate memory. [R5 vs R4](mistral5-nano-5090/r5.md#results) covers the gains and slower cases. [Full credits](mistral5-nano-5090/credits.md#combined-nano-changes-after-r4)

**[Christmas update · R4](mistral5-nano-5090/r4.md)** covers streaming, tool calls, FP8 scoring and GPU memory pressure. The comparisons against upstream on this page used R3.

With identical compiler settings, [upstream](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) reached 388.9 tokens/s in conversation and [this fork](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) reached **456.6 tokens/s (+17.4%)**. In a separate server test, the profiled build answered 20 chat and prose requests in **132.90 seconds** of total request time, down from **165.85 seconds**. Both tests used one overclocked RTX 5090 at 600 W.

Start with [64K](mistral5-nano-5090/nano-64k.json) for chat or [1M](mistral5-nano-5090/nano-1m.json) for long documents. Returning to a 48K document took 0.68 seconds of prompt time on the 1M profile. On 64K, the same return took 2.88 seconds and was slower than upstream.

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

## Multi-GPU feedback

I’ve only tested this release with **one RTX 5090**. I haven’t tested multiple GPUs yet. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

## Build Nano and start a local server

Use Linux x86-64. The test machine had a 32 GiB RTX 5090 and 48 GiB of RAM. This source release includes neither model weights nor a prebuilt executable. Start with the [compiler and CUDA dependencies](mistral5-nano-5090/build.md#dependencies).

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.6 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
cd basalt-zen5-5090-nano
./build-nano
uv sync --locked
~~~

- For **chat**, start with [64K](mistral5-nano-5090/nano-64k.json). For **long documents and tools**, use [1M](mistral5-nano-5090/nano-1m.json). Both use FP8 KV, automatic expert placement, 15 CPU workers and speculation level 4. Vision is off.
- [Convert the checkpoint](mistral5-nano-5090/weights.md#download-and-convert), then [set the model path and launch the server](mistral5-nano-5090/setup.md#4-start-a-local-server). The web UI and OpenAI-compatible API listen on loopback port 18187.
- The default build targets Zen 5. On other supported x86-64 CPUs use `./build-nano --portable` in a clean directory. See [build options](mistral5-nano-5090/build.md) and [optional PGO and BOLT training](mistral5-nano-5090/profiles.md).

## Which Nano weights we used

We used a 55.15 GiB MXFP4 pack of [Nano Heretic](mistral5-nano-5090/weights.md), with the three-token drafter included. Heretic changes how often the model declines requests. In the checkpoint publisher’s earlier 168-question comparison it got two more right at low reasoning effort and one fewer right at high effort than the original. See the [original checkpoint comparison, conversion steps and pack checksum](mistral5-nano-5090/weights.md#why-we-use-heretic) for the limits of that result.

## What changed against upstream Basalt

We built [upstream `d7f166a2bb`](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) and [R3 `104b9ae258`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) with the same Zen 5 and CUDA flags. Neither used PGO or BOLT. Upstream was the head of `main` we pinned for these tests. The fork descends from [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0).

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/upstream-phone.png">
  <img src="mistral5-nano-5090/images/upstream-web.png" alt="Matched native builds, automatic placement. Conversation +17.4%, prose +17.2% and structured output +17.5%." width="100%">
</picture>

| Workload | Upstream | Christmas Edition | Change | Same placement¹ |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 388.9 | **456.6** | +17.4% | +9.0% |
| Prose | 413.8 | **484.9** | +17.2% | +6.1% |
| Structured output | 1,742.9 | **2,048.2** | +17.5% | +3.6% |
| Read 14,856 tokens | 21,223.2 | **22,041.7** | +3.9% | +1.1% |
| Read 59,331 tokens | 22,842.5 | **23,899.7** | +4.6% | +4.8% |

¹ Rates are tokens/s with automatic expert placement. The final column shows a separate comparison with 4,147 fixed GPU slots and the same expert ranking on both sides. Each mean covers two fresh runs per build, measured in upstream, fork, fork, upstream order. Output lengths varied. [All eight runs, settings and memory use](mistral5-nano-5090/upstream.md).

The test used a 1,048,576-token limit, FP8 KV and 15 workers. Automatic placement gave R3 more GPU space for experts. The fixed-placement runs help separate that effect. [Benchmark data](mistral5-nano-5090/upstream-results.json) · [Run table](mistral5-nano-5090/upstream-runs.csv)

## Chat, prose, structured output and time to the first answer

The fork here uses GCC profile-guided optimization and LLVM BOLT. The upstream executable is the same native build as in the source comparison. This test measures the combined effect of the fork and its build recipe.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/service-phone.png">
  <img src="mistral5-nano-5090/images/service-web.png" alt="20 chat and prose replies. Pooled generation rose from 435.31 to 543.19 tokens per second on the 1M profile." width="100%">
</picture>

| Profile and task | Requests per build | Upstream (tokens/s) | Profiled R3 (tokens/s) | Change |
| --- | ---: | ---: | ---: | ---: |
| 1M · Chat | 10 | 405.61 | 502.53 | +23.9% |
| 1M · Prose | 10 | 454.86 | 565.60 | +24.3% |
| 1M · Combined | 20 | 435.31 | 543.19 | +24.8% |
| 1M · Seeded | 20 | 418.31 | 515.98 | +23.3% |
| 1M · JSON inventory | 3 | 686.94 | 1,036.88 | +50.9% |
| 64K · Seeded | 6 | 402.30 | 444.64 | +10.5% |

The combined row pools the ten chat and ten prose requests above it. In those 20 requests, both engines received the same prompts without a fixed seed and generated different replies. Totals include reasoning tokens. We divide all generated tokens by total engine decode time. Each profile ran once per build.

- **First output.** The median time to the first streamed text fell from 108 to 77 ms. The first visible answer followed reasoning, at a median of 7.91 vs 7.06 seconds.
- **History.** The 32 scored checks produced identical expected visible replies. Total wall time fell from 27.14 to 13.06 seconds. Reusing more prompt tokens explains part of the difference.
- **Structured output.** Both builds returned all three 72-row inventories correctly. Repeated patterns can produce much higher rates than normal prose.
- **Tools and edits.** Both passed all three tool-call formatting tests, three document checks and 13 edit checks. No external tool ran.

[Server protocol, limitations and results](mistral5-nano-5090/serving.md) · [Per-request data](mistral5-nano-5090/serve-results.json) · [Pooled measurements](mistral5-nano-5090/measurements.json)

## Returning to a document and editing it

We submitted a 48,473-token plain-text document, switched requests, returned with a new question, then edited the document late in the text. These are prompt processing times, before generating the answer.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/cache-phone.png">
  <img src="mistral5-nano-5090/images/cache-web.png" alt="Three document reads. The 1M profile saved 3.02 seconds and the 64K profile cost 2.22 seconds more than upstream." width="100%">
</picture>

| Profile | First read | Return | Edit | Reused on return and edit |
| --- | ---: | ---: | ---: | ---: |
| 64K upstream | 2.164 s | 2.143 s | 2.170 s | 0 |
| 64K R3 | 2.928 s | 2.880 s | 2.893 s | 0 |
| 1M upstream | 2.102 s | 2.086 s | 2.136 s | 0 |
| 1M R3 | 1.946 s | 0.681 s | 0.673 s | 32,768 each |

**The 1M build saved 3.02 seconds across the three reads.** At 64K neither engine reused the plain-text prefix. The same three reads took a combined 2.22 seconds longer on R3 than upstream. Small raw prompts and changes to the beginning of the document also missed the new checkpoint.

The extra [1M checkpoint](mistral5-nano-5090/changes.md) requires an eligible plain-text prompt, capacity for another checkpoint and an unchanged prefix. The measured savings apply specifically to this return and edit sequence.

## From 1K to 1M input tokens

Each cell reads **upstream → profiled R3**. At each length we first sent a fresh prefix 63 tokens shorter than the listed input and requested one output token. The chat and prose columns show two separate 256-token continuations after the prefix was cached. We ran one native sweep per build with repeated text. R3 was faster on all 18 continuations. The generated text differed in each pair.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/context-phone.png">
  <img src="mistral5-nano-5090/images/context-web.png" alt="Generation with cached prefixes from 1,024 to 1,047,552 input tokens." width="100%">
</picture>

| Input tokens | Cold prefix (s) | Chat (tokens/s) | Prose (tokens/s) |
| --- | ---: | ---: | ---: |
| 1,024 | 0.632 → 0.290 | 302.2 → 392.5 | 388.6 → 468.5 |
| 8,192 | 0.616 → 0.485 | 356.3 → 422.4 | 408.4 → 468.2 |
| 32,768 | 1.405 → 1.369 | 337.6 → 368.6 | 400.6 → 462.9 |
| 65,536 | 2.871 → 2.667 | 341.4 → 415.0 | 390.0 → 461.1 |
| 131,072 | 6.035 → 5.620 | 310.9 → 382.0 | 386.3 → 427.1 |
| 262,144 | 12.877 → 11.938 | 326.7 → 425.5 | 373.7 → 446.5 |
| 524,288 | 26.864 → 24.426 | 317.9 → 351.6 | 316.6 → 357.4 |
| 786,432 | 42.459 → 38.921 | 295.2 → 341.6 | 307.7 → 342.8 |
| 1,047,552 | 59.543 → 57.857 | 259.5 → 288.8 | 250.0 → 309.5 |

[Context measurements with exact token reuse](mistral5-nano-5090/context.csv) · [Workload definitions](mistral5-nano-5090/context.py)

## What stays in VRAM and what runs in system RAM

Nano uses 512 routed experts per layer. Frequently used experts stay in VRAM. Others live in RAM, where CPU workers can run them or send temporary copies to the GPU. With either context limit the fork gave 20 more experts per layer a permanent place in VRAM. Neither build spilled expert weights to disk.

| HTTP profile | GPU / RAM experts per layer | Expert RAM (MiB) | KV budget (MiB) | Free VRAM at load (MiB) | Free VRAM at end (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K · Upstream | 217 / 295 | 27,361 | 696 | 4,211 | 1,261 |
| 64K · R3 | 237 / 275 | 25,512 | 598 | 2,911 | 1,769 |
| 1M · Upstream | 143 / 369 | 34,201 | 6,831 | 10,509 | 4,703 |
| 1M · R3 | 163 / 349 | 32,353 | 6,733 | 6,117 | 1,627 |

These figures describe the [server sessions](mistral5-nano-5090/measurements.json) on this machine. The KV budget covers cells and per-slot state. The free VRAM columns are snapshots. Temporary expert copies can use spare space and give it back for prompt processing.

## Portable and Zen 5 builds on the same CPU

Both builds use [the same R3 source](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c), 64K context, FP8 KV and automatic placement on the EPYC 4585PX. Each rate is the mean of two fresh runs in tokens/s. Neither recipe showed a consistent advantage. The Zen 5 recipe changes several flags including link-time optimization, so this comparison measures the recipe as a whole.

| Workload | Portable | Zen 5 | Change |
| --- | ---: | ---: | ---: |
| Conversation | 424.16 | 420.78 | -0.80% |
| Prose | 428.47 | 420.67 | -1.82% |
| Structured output | 1,522.27 | 1,534.29 | +0.79% |

[Build comparison data](mistral5-nano-5090/benchmarks.json) · [Reproduce it](mistral5-nano-5090/reproduce.md)

## What changed since Preview 2

- **R1** keeps eligible expert weights on the GPU when short-context INT8 sessions grow their KV cache. The supplied profiles use FP8, so this path was inactive in the main comparisons.
- **R2** processes four groups of queries together during long prompt reads. Upstream now has related work. The earlier gains against Preview 2 are listed separately in the [validation history](mistral5-nano-5090/validation.md).
- **R3** uses full groups inside a partially filled prompt chunk and adds the 1M plain-text checkpoint.
- **[R6](mistral5-nano-5090/r6.md)** speeds up reading long inputs on one GPU.
- **[R5](mistral5-nano-5090/r5.md)** improves structured copies and hardens tool calls and request handling.
- **[R4](mistral5-nano-5090/r4.md)** groups ready tokens, preserves literal text and empty retries, pipelines one long-read scoring step and checks available VRAM before restoring expert copies.

[Engine changes and conditions](mistral5-nano-5090/changes.md) · [File-by-file changes](mistral5-nano-5090/files.md) · [R6 patch from the Christmas R5 tag](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-r6.patch) · [R5 patch from the Christmas R4 tag](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-r5.patch) · [R4 patch from the Christmas R3 tag](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-r4.patch) · [R3 patch from v0.11.0](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-engine.patch) · [R3 patch from Preview 2](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-r3.patch)

The [optional BF16 attention patch](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.6/nano-bf16-attention.patch) is a diagnostic. The measured builds leave it out.

## Correctness checks and limits

Each fresh R3 build passed all 23 CPU and 14 GPU tests. The Python suite passed 271 tests and 764 subtests. On a fixed placement, portable and Zen 5 produced the same 768 greedy tokens across three prompts.

The fork and upstream generated different text in the context sweep. These results cover speed and specific checks. They do not establish an accuracy ranking or multi-GPU support. R4 split the four files that exceeded the upstream 1,000-line style limit in R3. The [validation notes](mistral5-nano-5090/validation.md) identify them and explain the earlier staging assertion.

[Test results](mistral5-nano-5090/candidate-checks.json) · [Earlier precision checks](mistral5-nano-5090/checks.json) · [Reproduce the checks](mistral5-nano-5090/reproduce.md)

## Test hardware, clocks and compiler settings

We tested with an AMD EPYC 4585PX, 16 Zen 5 cores, 48 GiB of DDR5-8400 and one 32 GiB RTX 5090 at 600 W. We ran CachyOS with a custom AutoFDO and Propeller kernel, NVIDIA 620.85.02, CUDA 13.5.79 and GCC 16.2.1.

The GPU was overclocked. The build leaves your clocks and power limits alone. [Offsets, system settings and build hashes](mistral5-nano-5090/hardware.md) · [Native build flags](mistral5-nano-5090/build.md) · [Profile training](mistral5-nano-5090/profiles.md)

## Contributors, original work and licenses

Thank you to [Jesús Gulfo (jesdga95)](https://github.com/jesdga95) and the [Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) for the engine, Nano support, converter, server and testing tools. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. [synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) published the Heretic checkpoint.

[slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork. The implementation builds on contributions from 7catdev, archafton and many other Basalt developers, with code and ideas from the ggml and llama.cpp authors, NInfer and BasaltTP. Several changes also reached upstream. The [full attribution record](mistral5-nano-5090/credits.md) links the original work, adaptations, model sources, tools, fonts and artwork.

[MIT license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/LICENSE) · [Third-party notices](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES) · [Model terms](mistral5-nano-5090/weights.md#licenses) · [Support upstream](https://github.com/sponsors/jesdga95)
