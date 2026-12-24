# Nano on one RTX 5090 · Historical measurements

[RTX 5090 guide](../mistral5-nano-5090.md) · [Weights](weights.md) · [Engine changes](changes.md)

On 23 December 2026, two successive local builds ran the same workload. **The update used 284 MiB less peak VRAM and returned visible text sooner on 13 of 16 short reads.** Generation across 20 sampled chat and prose replies stayed close at 558.2 and 556.3 tokens/s.

Both builds used GCC profile-guided optimization and LLVM BOLT. The comparison measures a complete service update, including changes to memory allocation, prompt processing and the VRAM reserve. Each build ran once per workload. Stock Basalt and independent source rebuilds were outside this comparison.

The [measurement data](measurements.json) include paired timings, accepted draft counts, prompt progress and replay hashes. In the main comparison, **before** means the previous local build (source tree `490e6817`) and **after** means the updated local build (`25a3a4fe`). Both used [the same Basalt base](https://github.com/jesdga95/basalt/commit/a6fe1b60616c838cd158c242befae42fd6df29f6).

## What ran

The test used the [Heretic pack](weights.md) with MXFP4 experts and its MTP drafter. Its SHA-256 was `fa971b9b3335488ff39688beb3fbdb8372d37e76cc4e7163caddd52348c4bdf3`.

| Setting | Measured text service |
| --- | --- |
| Host | Linux, RTX 5090 at 600 W, EPYC 4585PX, 48 GB DDR5, CUDA 13.5 |
| Request capacity | One active request, 1,048,576 total positions, FP8 KV, vision off |
| Generation | `spec=4`, up to three MTP proposals, `BASALT_NANO_HEAD=1` |
| Expert placement | Automatic, 5,974 GPU slots, 15 CPU workers |
| Reserves | 4,096 MiB RAM, 512 MiB VRAM before and 798 MiB after |
| Prompt checkpoints | Nine, 304 MiB pool, 256-token root |
| Parked conversations | Up to ten sharing 2,560 MiB, 6,144 MiB minimum free RAM |

The service reported **7.8 seconds** to load weights on each build. From container launch to the first streamed token of the initial scripted request took 9.90 and 9.96 seconds. These two starts included service initialization and client polling. The file cache state was uncontrolled.

## Which latency matters?

The client measured elapsed time from the start of each local HTTP request. The first streamed token can contain reasoning. First visible text means the first non-whitespace answer content. Prompt time comes from the server. These intervals overlap.

Of 33 scripted requests, 16 had 401–1,024 new tokens by the selection rule. The actual range was 416–915. Ten had no cached prefix and six reused 31,744–36,160 tokens. The two builds returned the same visible answers and reused the same token counts on all 33. Reasoning matched on 20.

| Short reads, 16 paired requests | Before median | After median | Median saving per pair | Faster |
| --- | ---: | ---: | ---: | ---: |
| Server prompt time | 186.65 ms | 179.60 ms | 6.55 ms | 15 |
| First streamed token | 195.48 ms | 186.88 ms | 6.39 ms | 15 |
| First visible text | 294.69 ms | 284.45 ms | 3.19 ms | 13 |
| Complete request | 299.61 ms | 289.66 ms | 3.10 ms | 13 |

Subtracting the two visible-text medians gives 10.24 ms. Subtracting each matched pair first gives a median saving of 3.19 ms and a total saving of 196.64 ms. The six requests with a cached prefix accounted for 129.02 ms of that total.

## Sampled chat and prose

The service then ran a warmup, ten chat prompts and ten prose prompts in alternating pairs, followed by three catalog requests. Each build ran the sequence once. The client left the seed unset. The service used temperature 1.0, top-p 1.0 and min-p 0.005. No reply hit the 6,144-token cap.

| Workload | Before tok/s | After tok/s | Draft acceptance before → after | Generated tokens per window before → after |
| --- | ---: | ---: | ---: | ---: |
| Chat | 511.5 | 509.7 | 53.68% → 52.85% | 1.984 → 1.974 |
| Prose | 589.3 | 582.3 | 60.81% → 59.86% | 2.351 → 2.313 |
| Pooled | 558.2 | 556.3 | 58.23% → 57.59% | 2.202 → 2.190 |

Rates divide total generated tokens, including reasoning, by total engine generation time. The updated build produced 65,888 tokens in 118.436 seconds. Of those, 57,628 were reasoning tokens. Median time to the first streamed token was **60.59 ms**. Median time to the first visible text was **5.85 seconds**. These longer writing requests differ from the short scripted checks.

The verifier accepted 35,783 of 62,136 proposed tokens. Dividing the 65,888 generated tokens by 30,090 verification windows gives 2.190 tokens per window. This ratio counts all generated tokens, including tokens outside the draft proposals.

A separate check used seven chat and seven prose prompts with explicit seeds and a 1,792-token cap. Two prose replies per build hit the cap. Pooled rates were 517.9 and 520.7 tokens/s. Setting a seed changes draft sampling. All 14 pairs differed in visible wording, so these runs establish neither deterministic output nor a sustained generation gain.

## Long prompts

Each catalog was a fresh prompt. Both builds returned all nine requested values across the three replies. The check searched for each expected value in the answer. It did not grade the rest of the writing.

| Input tokens | Before prompt | After prompt | Before tok/s | After tok/s | After draft acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,171 | 673.6 ms | 670.2 ms | 566.0 | 568.8 | 62.53% |
| 64,448 | 2,683.5 ms | 2,689.7 ms | 592.7 | 627.2 | 66.89% |
| 128,818 | 5,446.3 ms | 5,421.2 ms | 615.8 | 552.4 | 64.23% |

At 128,818 input tokens, the answer length fell from 5,020 to 3,443 generated tokens. Time per verification window improved from 4.80 to 4.60 ms, but tokens per window fell from 2.95 to 2.54. One sampled answer at each length cannot isolate the effect of context on generation.

### A separate million-token replay

The updated engine read **1,043,037 tokens in 54.185 seconds**, about 19,250 tokens/s. This diagnostic froze placement at 4,292 expert slots, used a 512 MiB VRAM reserve and disabled prompt caching. The measurements below are cumulative milestones within that one read. The next 46 forced scores matched the reference. This run measured prompt processing and replay fidelity only.

| Prompt positions reached | Elapsed time |
| ---: | ---: |
| 65,536 | 2.725 s |
| 131,072 | 5.585 s |
| 262,144 | 11.818 s |
| 524,288 | 24.706 s |
| 786,432 | 38.741 s |
| 1,043,037 | 54.185 s |

## Where memory went

The updated text service used a 6,733 MiB KV pool. Each expert layer had 163 permanent GPU slots and 349 experts in RAM. When prompt workspaces were free, the GPU could hold 206 slots per layer across 28 target layers and one draft layer. That gives the reported 5,974 slots. Host experts used 32,353 MiB. No expert needed file-only storage.

| Observation | Before | After |
| --- | ---: | ---: |
| Free VRAM before allocating the expert cache | 26,809 MiB | 27,095 MiB |
| Peak sampled GPU memory across the service run | 31,964 MiB | 31,680 MiB |
| Minimum available system RAM during the run | 7,292 MiB | 7,307 MiB |
| CPU suffix index at 1,043,037 tokens | 104.00 MiB | 40.44 MiB |
| Peak CPU suffix index while growing | 153.00 MiB | 57.44 MiB |

The GPU measurements cover the whole device. The service recorded no swap use or out-of-memory kills. System-wide swap counters did move. The last two rows come from a separate CPU allocation probe that excluded input and output buffers. It appended up to 32 tokens at a time and compared 32,595 lookups, including empty results. Both implementations produced the same proposals.

## What the fidelity checks establish

Both engines received identical token IDs and FP8 KV. Each comparison used all 262,144 FP32 log probabilities and checked the position and target ID. The reference was the previous local build using the same quantized pack. A full-precision model comparison was outside this test.

| Forced replay | Cases | Identical rows | Coverage |
| --- | ---: | ---: | --- |
| Automatic placement | 26 | 1,733 / 1,733 | Prompts through 302,977 tokens |
| Short reads and transitions | 42 | 728 / 728 | Includes both sides of the 320- and 1,024-row thresholds |
| Warm continuation | 8 | 365 / 365 | Includes six successive reads reusing a third layer |
| Fixed placement | 11 | 501 / 501 | Includes the 46 scores after the million-token prompt |

Across all four panels, **3,327 of 3,327 rows matched byte for byte**. Automatic placement accounted for 2,826 rows. The 501 fixed-placement reference rows came from three archived replays. Top choices also matched. Mean, median, nearest-rank p99 and maximum KL divergence from the previous distribution were all zero nats in each panel.

Two alternatives show why the settings matter.

- With the original 512 MiB reserve, a development build chose 6,061 GPU expert slots. Top choices matched on 1,599 of 1,733 rows, with mean KL 0.2131 nats. Increasing the reserve to 798 MiB restored the original placement on this card. Other systems can choose a different placement.
- Enabling `BASALT_NANO_KEEP_LAYER4=1` for generation passed all 33 scripted requests but changed three of 365 warm top choices. Mean KL was 0.002143 nats and maximum KL was 0.083474. The measured service kept this experiment off. The public preview omits the switch.

The updated build also passed 13 host test suites, 58 scripted service checks, six image or mixed-text checks, two checks without speculation and three ordinary tool requests. Two additional fixtures forced a malformed first tool call. The streamed and non-streamed responses each retried once and returned one valid call. No external tool ran.

## Earlier document and table tests

These tests used a separate pair of local builds. The newer build in this section became the **before** build in the main comparison. The results describe earlier changes to checkpoint retention and table generation.

| After ten turns on a system document | Cached tokens before → after | First streamed token before → after |
| --- | ---: | ---: |
| New question | 32,768 → 56,676 | 1,041.4 → 54.7 ms |
| Late edit | 32,768 → 32,768 | 1,028.2 → 1,021.0 ms |
| Return to the original | 56,676 → 56,676 | 46.6 → 52.5 ms |

Three streamed table requests took 2,022.0 and 1,768.0 ms in total, including prompt processing. One answer changed spacing. In a separate greedy engine test with 4,292 fixed slots, all 1,532 table tokens matched and decode time fell from 8,958.6 to 5,265.8 ms.
