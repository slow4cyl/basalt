<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-mobile.jpg">
  <img src="mistral5-nano-5090/images/r9-desktop.jpg" width="100%" alt="A single copper column rises among dark basalt pillars.">
</picture>

# Basalt Nano · R9

**Mistral 5 Nano on AMD Zen 5 and one NVIDIA GeForce RTX 5090**

[**Download R9**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/basalt-zen5-5090-nano-0.11.0.9.tar.gz) · [Quick start](mistral5-nano-5090/setup.md) · [Weights](mistral5-nano-5090/weights.md) · [Benchmarks](mistral5-nano-5090/r9-results.md) · [Credits](mistral5-nano-5090/credits.md) · [Release files](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.9)

This independent [Basalt](https://github.com/jesdga95/basalt) fork runs the web UI and OpenAI-compatible API locally on Linux x86-64. R9 brings the R7 and R8 local builds into one source prerelease. You can upload a picture once, ask about a crop, switch conversations and watch generation speed while the answer streams.

R9 averaged **468.9 tokens/s** in conversation against **382.2** on [upstream Basalt `81a9943788`](https://github.com/jesdga95/basalt/commit/81a9943788697c9becc04f7c9dd0d956d32fa8be) with both engines using automatic placement on one RTX 5090 at a 600 W limit.

[Which weights?](#why-nano) · [Build](#build-and-start-the-server) · [Upstream comparison](#r9-vs-upstream-basalt) · [1M scaling](#from-1k-to-1m-input-tokens) · [Document reuse](#returning-to-a-document) · [Image example](#try-the-image-session)

## R9 vs upstream Basalt

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-native-phone.png">
  <img src="mistral5-nano-5090/images/r9-native-web.png" width="100%" alt="R9 versus upstream Basalt. Automatic placement gave R9 +22.7% for conversation. With identical placement the change was +9.1%.">
</picture>

We compared [upstream Basalt from December 26](https://github.com/jesdga95/basalt/commit/81a9943788697c9becc04f7c9dd0d956d32fa8be) with [the R9 release source](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/b8fded2db0a836b86cde653cc2a679d930519d9f). We used identical Zen 5 and CUDA flags without PGO or BOLT. All measurements used the same Heretic pack, FP8 KV and 15 CPU workers on an overclocked RTX 5090 at a **600 W limit**, an EPYC 4585PX and 48 GiB of DDR5-8400.

With automatic placement, R9 kept **163** experts per layer on the card and upstream kept **145**. Fixing both to the same 143 per layer changed the conversation advantage from **+22.7%** to **+9.1%**. Each rate averages two fresh launches per build. [All runs and settings](mistral5-nano-5090/r9-results.md#native-runs).

### Automatic placement

| Tokens/s | Upstream | R9 | Change |
| --- | ---: | ---: | ---: |
| Conversation | 382.2 | 468.9 | +22.7% |
| Prose | 408.5 | 477.4 | +16.9% |
| Structured output | 1,736.6 | 2,060.4 | +18.6% |
| Read 14,856 tokens | 21,735.3 | 22,009.1 | +1.3% |
| Read 59,331 tokens | 23,737.5 | 23,813.5 | +0.3% |

### Fixed placement

| Tokens/s | Upstream | R9 | Change |
| --- | ---: | ---: | ---: |
| Conversation | 196.3 | 214.2 | +9.1% |
| Prose | 275.2 | 291.7 | +6.0% |
| Structured output | 388.5 | 404.7 | +4.2% |
| Read 14,856 tokens | 20,633.3 | 20,547.7 | -0.4% |
| Read 59,331 tokens | 23,586.2 | 23,718.2 | +0.6% |

The fixed runs use the same 4,147 slots and expert ranking, with promotion and eviction disabled. Both tests use a 1,048,576-token limit. [Run-by-run measurements](mistral5-nano-5090/r9-results.md#native-runs).

## From 1K to 1M input tokens

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-context-phone.png">
  <img src="mistral5-nano-5090/images/r9-context-web.png" width="100%" alt="Chat and prose from 1,024 to 1,047,552 input tokens. At the final length, R9 delivered 298.8 and 258.7 tokens/s respectively.">
</picture>

At **1,047,552 input tokens**, the R9 run generated **298.8 tokens/s for chat** and **258.7 for prose**. Upstream reached 264.5 and 301.8 respectively. These are follow-up answers after caching the document.

Reading the long prefix for the first time took **56.81 s** on R9 and **58.71 s** on upstream. R9 led on **17 of 18** continuations. Both engines ran each length once.

**Why prose dipped at 1M.** The two answers differed. For 256 tokens of prose, upstream accepted 149 draft tokens and needed 107 decode passes. R9 accepted 104 and needed 152. Each pass was quicker on R9, but the extra passes took longer overall. One continuation cannot establish a general slowdown.

[All nine lengths and cold reads](mistral5-nano-5090/r9-results.md#context-sweep) · [Raw context data](mistral5-nano-5090/r9-context.csv) · [Server requests](mistral5-nano-5090/r9-http.csv) · [Native runs and compiler settings](mistral5-nano-5090/r9-study.json)

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

Nano has 95 billion parameters and activates about 7 billion per token. It combines a million-token window, a vision encoder and a built-in three-token drafter. The 55.15 GiB pack spans the card and system RAM. Keeping frequently used experts on the GPU lets us run the whole model on one 32 GiB card with help from the CPU.

### Which weights should I use?

![A cutaway in rough volcanic rock reveals tightly stacked sheets of copper.](mistral5-nano-5090/images/r9-weights.jpg)

- **[Original Mistral 5 Nano Preview](models/mistral5.md#pack)** keeps Mistral’s original response behavior. [jesdga’s Basalt pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) is a ready-made option.
- **[synthetic0x’s Heretic](mistral5-nano-5090/weights.md#why-we-use-heretic)** is the checkpoint we chose for fewer refusals while retaining the experts, vision encoder and drafter. All speed tests here use our [local conversion](mistral5-nano-5090/weights.md#download-and-convert). It keeps the MXFP4 expert codes and rounds selected projections to MXFP8.

| Publisher’s comparison | Original | Heretic |
| --- | ---: | ---: |
| MMLU-Pro correct, low effort | 129/168 | 131/168 |
| MMLU-Pro correct, high effort | 135/168 | 134/168 |
| Refusals, low effort | 18/24 | 0/24 |
| Refusals, high effort | 19/24 | 0/24 |

The publisher ran these checks in vLLM. Answering more often says little about accuracy. Heretic got two more questions right at low effort and one fewer at high effort. [Paired results, precision checks and limitations](mistral5-nano-5090/weights.md#why-we-use-heretic).

## Build and start the server

![Illustration of a three-fan graphics card and two copper-clad memory modules on a dark motherboard.](mistral5-nano-5090/images/r9-workstation.jpg)

*Illustration of a single-card setup. The tests used 32 GiB VRAM and 48 GiB system RAM.*

Check the [Linux, CUDA and compiler prerequisites](mistral5-nano-5090/build.md#dependencies). The source release needs a separate Nano weight pack. If you already run R6, keep your compatible pack and [rebuild in a clean directory](mistral5-nano-5090/r9.md#upgrade-from-r6).

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.9 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
cd basalt-zen5-5090-nano
./build-nano
uv sync --locked
~~~

On another supported x86-64 CPU, use `./build-nano --portable` in a fresh checkout. [Set an absolute model path and start the server](mistral5-nano-5090/setup.md#4-start-a-local-server). Open the web UI at [127.0.0.1:18187](http://127.0.0.1:18187). Use `mistral-5-nano` at the `/v1` API base.

| Choose a profile | When to use it |
| --- | --- |
| [64K](mistral5-nano-5090/nano-64k.json) | Short conversations and day-to-day coding. A smaller KV cache leaves room for more experts on the card. |
| [1M](mistral5-nano-5090/nano-1m.json) | Long documents, tools and repeated questions. The larger checkpoint budget can save a second read of an unchanged prefix. |

Both profiles use FP8 KV, automatic expert placement, 15 workers and speculation level 4. **`"fit-max-tokens": true`** caps requested output at the remaining space. The prompt itself still has to fit. Vision starts off. [Configure memory and worker counts](mistral5-nano-5090/setup.md#3-choose-a-profile).

## Chat, prose and structured output

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-service-phone.png">
  <img src="mistral5-nano-5090/images/r9-service-web.png" width="100%" alt="Six seeded chat and prose responses on both profiles. At the 1M limit upstream generated 428.1 tokens/s and R9 generated 509.9.">
</picture>

We sent both servers the same three chat and three prose prompts on each profile. With the 1M limit, total request time for those six answers was **23.80 s** on upstream and **20.09 s** on R9. The bars count all generated tokens, including reasoning. The JSON test showed a different result.

**The three HTTP inventories ran 22.4% slower on R9.** Both engines returned the same visible JSON. Upstream took 391 decode passes and R9 took 900. The native structured-output benchmark above uses a different prompt and showed an 18.6% gain. [Check the request records](mistral5-nano-5090/r9-http.csv).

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

### What speculation changes

![Three unmarked copper keycaps sit on mechanical switches set into slate.](mistral5-nano-5090/images/r9-draft.jpg)

The built-in drafter can suggest three tokens ahead. Basalt can also use longer matches from earlier text. The main model verifies proposals and can emit several tokens in a single pass. When it accepts fewer, generation needs more passes. The two engines can write different answers even with a fixed seed, so the number of accepted proposals and the length of the reply matter.

| Six replies | Tokens | Reasoning | Windows | Accepted | Drafted | At cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K · Upstream | 9,990 | 7,480 | 5,848 | 4,130 | 8,773 | 2/6 |
| 64K · R9 | 10,224 | 7,685 | 5,283 | 4,926 | 8,818 | 3/6 |
| 1M · Upstream | 9,924 | 7,518 | 5,112 | 4,801 | 9,249 | 0/6 |
| 1M · R9 | 10,004 | 7,514 | 5,046 | 4,946 | 9,368 | 2/6 |

## Returning to a document

![Three clothbound books with fanned ivory pages and copper tabs stand between pieces of basalt.](mistral5-nano-5090/images/r9-volumes.jpg)

We sent a 48,473-token inventory, switched to a coding request, returned with a new question and edited the inventory about three quarters of the way through. The bars add the three prompt times, including checkpoint restoration. They exclude generation and the intervening code request.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-cache-phone.png">
  <img src="mistral5-nano-5090/images/r9-cache-web.png" width="100%" alt="Returning to 48,473 tokens took R9 2.87 s with the 64K profile and 0.66 s with 1M.">
</picture>

R9 took **2.874 s** to return on 64K and **0.661 s** on 1M. Upstream took 2.142 s at 64K and 1.996 s at 1M. At 1M, R9 reused 32,768 tokens on the return and again on the edit. At 64K neither engine reused the prefix. The presets differ in checkpoint and memory settings as well as length. An edit early in the text can invalidate a saved prefix.

| Seconds | Read | Return | Edit | Total | Reused on return / edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K · Upstream | 2.163 | 2.142 | 2.166 | 6.470 | 0 / 0 |
| 64K · R9 | 2.920 | 2.874 | 2.886 | 8.679 | 0 / 0 |
| 1M · Upstream | 2.010 | 1.996 | 2.053 | 6.058 | 0 / 0 |
| 1M · R9 | 1.895 | 0.661 | 0.656 | 3.212 | 32,768 / 32,768 |

## Reading a new document

![A glowing copper river runs between terraces of dark basalt and vanishes into mist.](mistral5-nano-5090/images/r9-context.jpg)

The first request at each length reads a fresh prefix 63 tokens shorter than the target. The chat and prose prompts then add different endings, each requesting up to 256 new tokens. This repeated-text workload measures processing speed and cache reuse. It does not measure how accurately Nano recalls a fact buried in a million tokens.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-reads-phone.png">
  <img src="mistral5-nano-5090/images/r9-reads-web.png" width="100%" alt="Cold prefix times. At 1,047,489 tokens, upstream took 58.71 s and R9 took 56.81 s.">
</picture>

Each table entry reads **upstream → R9**.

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

## What fits on the card

![A layered blue-black silicon die bridges two dark circuit boards with copper traces.](mistral5-nano-5090/images/r9-memory.jpg)

Each layer has 512 routed experts. Frequently used experts stay on the card. The CPU runs other experts in RAM or sends temporary copies to the GPU. Neither engine spilled expert weights to disk. The first numeric column counts experts per layer. Memory figures are MiB. Free VRAM values are snapshots.

| Profile | GPU / RAM | Expert RAM | KV | Free at load | Free at end |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K · Upstream | 220 / 292 | 27,084 | 696 | 4,589 | 4,355 |
| 64K · R9 | 237 / 275 | 25,512 | 598 | 2,911 | 1,769 |
| 1M · Upstream | 145 / 367 | 34,017 | 6,831 | 10,517 | 4,751 |
| 1M · R9 | 163 / 349 | 32,353 | 6,733 | 6,117 | 1,633 |

The 1M profile reserves 712 MiB of VRAM and 4,096 MiB of RAM. It allows up to ten parked conversations in 2,560 MiB of RAM and keeps a 6,144 MiB free-memory floor. Other programs can affect how many conversations will fit.

## Tools and time to an answer

![Brass dividers, a mechanical pencil and a copper-rimmed dial gauge lie on dark slate.](mistral5-nano-5090/images/r9-tools.jpg)

The first streamed text can be part of the model’s reasoning. Visible answer time waits for the first non-whitespace answer text. To watch the rate while a reply streams, set `"timings_per_token": true` on Chat Completions. A measured rate needs at least two generated tokens. [Example requests](mistral5-nano-5090/r9.md#stream-chat-timings).

| 1M server | Upstream | R9 |
| --- | ---: | ---: |
| Six requests, wall time (s) | 23.80 | 20.09 |
| First streamed text (ms) | 108.3 | 74.3 |
| First visible answer (s) | 3.34 | 2.60 |
| 32 history turns, wall time (s) | 25.81 | 13.23 |

### Did the answers pass the checks?

| Check | Upstream | R9 |
| --- | ---: | ---: |
| History | 32/32 | 32/32 |
| Inventories | 3/3 | 3/3 |
| Document facts | 3/3 | 3/3 |
| Tool calls | 3/3 | 3/3 |
| Edits | 13/13 | 13/13 |

These synthetic checks score expected content and formatting. Tool tests validate calls without executing an external tool. [Timings, limits and individual answers by hash](mistral5-nano-5090/r9-results.md#server-requests).

## Try the image session

![A copper observatory on the left overlooks a river and a copper arch bridge on the right.](mistral5-nano-5090/images/r9-observatory.jpg)

Enable `"vision": "dynamic"` and `"vision-stream": true` in your local configuration, then restart the server. Send [the original JPEG](mistral5-nano-5090/images/r9-observatory.jpg) once. Use the returned `X-Basalt-Image-Session` header and the same image UUID for both follow-ups.

| View | `uuid_crop` in upright pixels |
| --- | --- |
| Observatory | `[60, 96, 508, 432]` |
| Bridge | `[948, 234, 1748, 684]` |

The last two coordinates are the exclusive right and bottom edges. The server retains the whole upload. Crop locally before sending if some pixels must remain private. [Run the Python example](mistral5-nano-5090/r9.md#reuse-an-image) · [Show generation speed while streaming](mistral5-nano-5090/r9.md#stream-chat-timings)

## What the fork adds

- **Images.** R9 keeps uploaded images in a caller’s session and lets the caller inspect a crop. The encoder sizes its temporary workspace to the prepared picture.
- **Reuse.** Image history and parked checkpoints can match even when identical text is split into different tokens. Eligible single-request reads build the suffix index in parallel.
- **API.** Streaming Chat Completions can report per-token timings. The Responses API includes timings on the final response. Both templates enable `fit-max-tokens`.

[Migration and examples](mistral5-nano-5090/r9.md) · [Implementation notes](mistral5-nano-5090/changes.md) · [All 13 contributions](mistral5-nano-5090/credits.md#changes-since-r6) · [Source manifest](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/source.json) · [Checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/SHA256SUMS)

## Checks and limits

The release code passed 4,004 Python tests with 74 skips and ten focused native host checks. All 114 HTTP statuses in release validation matched expectations, including six deliberate rejections. [Validation details](mistral5-nano-5090/r9-checks.json). These checks cover selected behaviors on a single card.

The test machine ran CachyOS, NVIDIA 620.85.02, CUDA 13.5.79 and GCC 16.2.1. The build leaves power limits and clocks alone. [Hardware and clocks](mistral5-nano-5090/hardware.md) · [Reproduce the measurements](mistral5-nano-5090/r9-results.md) · [Optional PGO and BOLT training](mistral5-nano-5090/profiles.md).

## Multi-GPU feedback

I’ve only tested this release with **one RTX 5090**. I haven’t tested multiple GPUs yet. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

## Credits

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork.

The [full credits and original contributions](mistral5-nano-5090/credits.md) cover all 13 PRs, earlier integrations, model sources, tools and artwork. See [the attribution ledger](mistral5-nano-5090/r9-attributions.json), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](../THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](../LICENSE). The [model weights have separate terms](mistral5-nano-5090/weights.md#licenses).
