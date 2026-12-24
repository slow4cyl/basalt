# Mistral 5 Nano on Basalt 0.11.0 · MXFP4 MTP · RTX 5090

**515 tok/s across 20 replies** · 491.5 in chat · 529.6 in prose

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/banner-phone.png">
  <img src="mistral5-nano-5090/images/banner-web.png" alt="Mistral 5 Nano on Basalt 0.11.0. MXFP4 weights with MTP on one RTX 5090. Zen 5 tuning is optional.">
</picture>

> **Using an AMD Zen 5 CPU?** Run `./build-nano --zen5`. On other supported CPUs, use `./build-nano`. Zen 5 tuning, PGO and BOLT are off by default.

[**Download source**](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/basalt-nano-0.11.0-5090.1.tar.gz) · [**Get the model**](mistral5-nano-5090/weights.md) · [64K config](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/nano-64k.json) · [1M config](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/nano-1m.json) · [Checksums](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/SHA256SUMS)

We ran **Nano Heretic** on one RTX 5090 and 48 GiB of RAM with PGO, BOLT and a 1M context limit. The prompts were short. The combined rate counts all 67,112 generated tokens, including reasoning, and excludes prompt time. The median wait for a visible answer was 6.2 seconds.

**Start with 64K** for everyday chat. Choose **1M** for long documents and tool results. Download the weights separately.

<details>
<summary><strong>Build and run Nano</strong></summary>

The measured model is [synthetic0x’s NemoChonk Nano 95B A7B Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c), converted locally to a 55.15 GiB Basalt pack. It uses **MXFP4** routed experts, **MXFP8** projections and an embedded MTP drafter. FP8 here refers to the KV cache. Heretic changes model behavior relative to Mistral’s original checkpoint.

Use a compatible `.basalt` pack or convert the checkpoint locally. The [conversion instructions](mistral5-nano-5090/weights.md) include the exact revision, download commands, disk requirements, license links and pack checksum. For the original Mistral model, see the [stock pack instructions](models/mistral5.md#pack). Its outputs and speeds may differ.

**Build requirements** · Linux x86-64 with AVX2, FMA and F16C, an SM 120 GPU, CUDA 13.0 or newer with cuBLAS and a compatible NVIDIA driver, GCC 13 or newer supported by your CUDA toolkit, CMake 3.24+, Ninja, Bash and Python 3.12–3.14. Use [uv](https://docs.astral.sh/uv/getting-started/installation/) for the API server. The measured host had 48 GiB RAM. Leave room for your OS and other processes.

~~~bash
release=https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1
curl -fLO "$release/basalt-nano-0.11.0-5090.1.tar.gz" &&
curl -fLO "$release/SHA256SUMS" &&
grep '  basalt-nano-0[.]11[.]0-5090[.]1[.]tar[.]gz$' SHA256SUMS | sha256sum --check - &&
tar -xzf basalt-nano-0.11.0-5090.1.tar.gz &&
cd basalt-nano-0.11.0-5090.1
~~~

Pick **one** build in a fresh source directory. Each writes `bin/basalt` and `bin/basalt-bench`. Use a separate extraction for each variant if comparing them.

~~~bash
./build-nano --zen5    # AMD Zen 5, including the EPYC 4585PX
~~~

~~~bash
./build-nano           # portable CPU defaults for supported x86-64 hosts
~~~

### What Zen 5 tuning enables, and how to add PGO or BOLT

`--zen5` sets `-DBASALT_HOST_TUNE=znver5`. CMake checks for GCC support across C, C++ and the CUDA host compiler. This changes instruction scheduling with `-mtune=znver5`. It leaves the baseline CPU instruction set and runtime vector checks intact. Neither helper sets a global `-march`. If the compiler rejects `znver5`, use a compatible GCC or the portable command.

The helper defaults to eight build jobs. Use `JOBS=4 ./build-nano --zen5` to limit parallel compilation. For custom builds, start from the [helper’s CMake arguments](../build-nano) and use the [profile training instructions](building.md#optional-host-optimizations).

| Optional CMake setting | What it needs |
| --- | --- |
| `-DBASALT_HOST_TUNE=znver5` | A supported GCC and a Zen 5 target for scheduling |
| `-DBASALT_PGO=GENERATE` then `-DBASALT_PGO=USE` | Representative requests with the same compiler and build directory |
| `-DBASALT_BOLT=ON` | LLVM BOLT, its instrumentation runtime and a local training run |

All three work independently. The kit contains no machine-specific profiles.


### Start with 64K

Set the absolute path to your pack. The command writes a local config in the source root. The templates bind only to loopback. Both use 15 pool workers to match the tested CPU. On other CPUs, remove `pool-workers` from the model entry to let Basalt choose.

~~~bash
export PACK=/absolute/path/to/NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt
uv sync --locked
profile=docs/mistral5-nano-5090/nano-64k.json
.venv/bin/python - "$profile" <<'PY'
import json, os, pathlib, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
cfg["models"][0]["model"] = str(pathlib.Path(os.environ["PACK"]).resolve(strict=True))
pathlib.Path("nano-local.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
bin/basalt serve --config nano-local.json
~~~

Open [the local UI](http://127.0.0.1:18187) when the model is ready. The OpenAI-compatible API uses `http://127.0.0.1:18187/v1` and the model alias `mistral-5-nano`. In another terminal, try a short request.

~~~bash
curl -fsS http://127.0.0.1:18187/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"Write the word basalt."}],"temperature":0,"max_tokens":128}'
~~~

For longer documents, stop the server and repeat the setup with `profile=docs/mistral5-nano-5090/nano-1m.json`. The context limit includes the prompt, tool results, reasoning and answer. Both supplied profiles have vision off.

</details>

<details>
<summary><strong>Nano preview vs upstream Basalt 0.11.0</strong></summary>

With automatic expert placement, the preview generated **39.9% more chat tokens per second** and **44.2% more prose tokens per second** than upstream. With the same experts fixed on the GPU, the gains narrowed to **4.4% in chat** and **1.7% in prose**.

Both portable builds ran on one RTX 5090 with a 600 W limit, the same Nano Heretic weights, FP8 KV, `--spec 4` and a 1M context limit.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/upstream-phone.png">
  <img src="mistral5-nano-5090/images/upstream-web.png" alt="Generation and prompt reading speeds on upstream and preview builds. The table below gives their rates and changes with automatic and fixed placement.">
</picture>

| Test | Upstream tok/s, auto | Preview tok/s, auto | Change, auto | Change, fixed |
| --- | ---: | ---: | ---: | ---: |
| Chat | 315.3 | 441.3 | +39.9% | +4.4% |
| Prose | 328.7 | 474.0 | +44.2% | +1.7% |
| Structured output | 1,493.1 | 1,984.2 | +32.9% | +2.6% |
| Read 14,856 tokens | 21,961.5 | 21,895.3 | −0.3% | −2.3% |
| Read 59,331 tokens | 22,710.4 | 23,713.4 | +4.4% | +4.3% |

On automatic settings, upstream kept 143 experts per layer on the GPU and the preview kept 163. The fixed runs used 143 and the same upstream ranking on both sides. Freezing placement also disables promotions, so this test cannot isolate the effect of the extra 20 experts. None of these eight runs spilled experts to disk.

Each number averages two runs per build. Small differences can reflect run-to-run variation. These are `basalt-bench` fixtures. The 515 tok/s figure at the top uses different prompts and a locally profiled server.

[Comparison and exact commands](mistral5-nano-5090/upstream.md) · [All eight runs](mistral5-nano-5090/upstream-runs.csv) · [Benchmark JSON](mistral5-nano-5090/upstream-results.json)

</details>

<details>
<summary><strong>Chat and prose speeds, answer latency and tool tests</strong></summary>

The server ran one request at a time with a 1,048,576-token limit, FP8 KV, `--spec 4` and a 15-worker CPU pool. These were short input prompts with room for long replies. See the long-prompt section for speeds as the context fills.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/service-phone.png">
  <img src="mistral5-nano-5090/images/service-web.png" alt="Breakdown of the measured output into reasoning and other tokens, plus median times to the first streamed text and first visible answer.">
</picture>

| Workload | Replies | Output tokens | Decode | Tok/s | Drafts accepted | First answer¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 10 | 24,567 | 49.99 s | 491.5 | 53.7% | 4.23 s |
| Prose | 10 | 42,545 | 80.33 s | 529.6 | 58.9% | 8.98 s |
| Combined | 20 | 67,112 | 130.32 s | 515.0 | 57.0% | 6.21 s |

¹ Median time to the first non-whitespace answer text, including any preceding reasoning. The first text in the stream arrived after a median **77.0 ms**. Reasoning accounted for 87.8% of output tokens. Each throughput figure divides all generated tokens in that group by the sum of their decode times.

The test alternated chat and prose prompts, reversing the order in each successive pair, after one excluded warm-up. No seed was set. Each reply had a 6,144-token ceiling. 0 of the 20 replies reached it. All rates count reasoning. Median answer latency uses the 20 replies with visible answer text. Prompts ranged from 44 to 60 tokens.

### Seeded checks

The same server also ran a fixed-seed panel with a 1,792-token output limit. The limit ended 1 chat and 3 prose replies. Those shorter runs are listed separately.

| Workload | Replies | Output tokens | Decode | Tok/s | Drafts accepted | First answer¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 10 | 14,985 | 32.24 s | 464.8 | 49.8% | 2.93 s |
| Prose | 10 | 17,542 | 34.46 s | 509.1 | 55.3% | 2.97 s |
| Combined | 20 | 32,527 | 66.70 s | 487.7 | 52.8% | 2.97 s |

### Structured output, documents and tools

| Check | Outcome |
| --- | --- |
| Three JSON inventory requests | All 216 rows correct, 1,017.4 tok/s |
| Three document questions, 16,171 to 128,818 input tokens | All nine facts found, 561.9 tok/s |
| Tool calls | All three passed |
| Document edits and chat switching | All 13 answers correct. The last three returns reused 56,676, 0, 56,676 positions. The middle return reread 32,768 positions the prior installation had reused. |

Repetitive JSON tends to yield more accepted drafts than conversational text. The chat and prose averages exclude these tasks.

[Request-level timings](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/measurements.json) · [Methods and limits](mistral5-nano-5090/validation.md)

</details>

<details>
<summary><strong>How speed changes from 1K to 1M input tokens</strong></summary>

At 524,288 input tokens the Zen 5 source build generated **355.2 tok/s in chat** and **324.4 in prose**. This test uses one greedy reply of up to 256 tokens per task and length. The questions follow repeated filler, which can affect draft acceptance. The chart measures generation after reading the prompt.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/context-phone.png">
  <img src="mistral5-nano-5090/images/context-web.png" alt="Measured generation and speculative acceptance at nine input lengths, listed in the table below.">
</picture>

| Input tokens | Chat tok/s | Prose tok/s | Drafts accepted, chat / prose |
| ---: | ---: | ---: | ---: |
| 1,024 | 383.69 | 442.14 | 50.4% / 46.9% |
| 8,192 | 444.83 | 448.49 | 57.1% / 51.4% |
| 32,768 | 376.69 | 379.26 | 48.7% / 46.9% |
| 65,536 | 383.58 | 402.26 | 60.4% / 47.4% |
| 131,072 | 391.74 | 364.72 | 57.0% / 48.1% |
| 262,144 | 385.14 | 377.41 | 57.7% / 53.0% |
| 524,288 | 355.16 | 324.38 | 59.9% / 51.8% |
| 786,432 | 333.90 | 320.24 | 59.8% / 63.4% |
| 1,047,552 | 289.59 | 270.04 | 62.6% / 56.0% |

Each labeled point is a separate input length. The final prompt leaves 1,024 positions for output within the 1,048,576-token limit. The test uses one warm engine, FP8 KV and `--spec 4`, without PGO or BOLT. Its fixed inputs differ from the conversational tests above.

[All 18 measurements](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/context.csv) · [Reproduction script](mistral5-nano-5090/context.py)

~~~bash
python3 docs/mistral5-nano-5090/context.py "$PACK" > context.csv
~~~

</details>

<details>
<summary><strong>What stays in VRAM and what runs in system RAM</strong></summary>

The active KV cache stays on the GPU in both profiles. The GPU and CPU share the routed experts. Increasing the context limit moves more expert work to system RAM. The engine can also use RAM for inactive conversations.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/memory-phone.png">
  <img src="mistral5-nano-5090/images/memory-web.png" alt="GPU and RAM expert homes out of 512 per target layer at 64K and 1M. The bar lengths exclude temporary copies.">
</picture>

| Observed on the test card | 64K | 1M |
| --- | ---: | ---: |
| Maximum positions, including output | 65,536 | 1,048,576 |
| GPU KV pool | 598 MiB | 6,733 MiB |
| GPU homes per target layer | 237 | 163 |
| RAM homes per target layer | 275 | 349 |
| File-only homes | 0 | 0 |
| VRAM reserve | 512 MiB | 712 MiB |

The 1M configuration uses a 712 MiB reserve to reproduce placement on this particular GPU. Other workloads, display use and drivers can change the available memory. Use the 64K profile if you cannot keep the 1M model resident. The 1M server also budgets 2,560 MiB for ten parked conversations and 304 MiB for checkpoints.

The engine reports **6,372 slots** on the 1M service. This includes copies and the drafter. Multiplying the permanent GPU count by the 28 target layers counts only their homes. CPU and GPU arithmetic can round differently. Match placement and KV format as well as sampling settings when comparing runs.

</details>

<details>
<summary><strong>Portable and Zen 5 builds compared on the same CPU</strong></summary>

Both builds ran the same three `basalt-bench` fixtures on the EPYC 4585PX. The chart shows the arithmetic mean of two runs per build in tok/s. The table lists every run in order. Zen 5 tuning averaged about 1.0% higher in chat, 0.2% higher in prose and 0.7% lower on structured output. The two builds were close enough that ordinary run-to-run variation could explain these gaps.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/speed-phone.png">
  <img src="mistral5-nano-5090/images/speed-web.png" alt="Portable and Zen 5 throughput in tokens per second at a 65,536-token limit. Both use the same GPU and CPU.">
</picture>

| Run | Build | Chat | Prose | Structured |
| ---: | --- | ---: | ---: | ---: |
| 1 | Portable | 418.6 | 422.0 | 1,529.1 |
| 2 | Zen 5 | 413.0 | 418.0 | 1,532.4 |
| 3 | Zen 5 | 414.5 | 417.8 | 1,471.9 |
| 4 | Portable | 400.5 | 411.9 | 1,496.0 |

The benchmark uses short, fixed fixtures, seed 1, a 65,536-token limit, FP8 KV, automatic expert placement and `--spec 4`. Neither build used PGO or BOLT. This 64K test compares only the compiler settings. The upstream comparison above uses a 1M context limit.

[Benchmark data](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/benchmarks.json) · [Exact command](mistral5-nano-5090/validation.md#reproduce-the-build-comparison)

</details>

<details>
<summary><strong>What changed from upstream Basalt 0.11.0</strong></summary>

This preview starts from [Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0), commit [`14a54d7236`](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6). The measured engine is [`74085edc1d`](https://github.com/slow4cyl/basalt/commit/74085edc1dbf4ee716975ddc4f1174fd64d7688d). The two-stage verification head and optional host build settings already ship upstream.

- **Long replies** can keep temporary expert copies when the KV cache grows, avoiding repeated transfers from RAM.
- **Short prompts** reuse transfer buffers and overlap eligible CPU and GPU work.
- **Long chats** preserve the system prefix and reuse eligible conversation checkpoints.
- **Repeated text** can use up to 32 verification positions. The ordinary MTP setting stays at four. A memory guard reduces the width when necessary.
- **Memory** uses a single aligned allocation for dense weights and stores older suffix positions only for repeated keys.
- **Tools** can recover once from a malformed nested call. The Messages API honors single-call requests.
- **Vision** can stream encoder weights from the model file to reduce pinned RAM use.

[Detailed changes by subsystem](mistral5-nano-5090/changes.md) · [All changed files](mistral5-nano-5090/files.md) · [Patch against v0.11.0](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/nano-engine.patch) · [Source manifest](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/source.json)

</details>

<details>
<summary><strong>Correctness checks and known limits</strong></summary>

The 20-reply chat and prose panel ran on the optimized local server. The upstream comparison uses two portable builds. The profiled HTTP server has no matched upstream timing.

**Long prompts can produce different outputs.** With automatic placement, this build and the previous local engine preferred the same next token on 1,601 of 1,733 forced positions. Mean KLD was 0.194502 nats. This measures a change in probabilities between two engines with the same weights. It cannot establish a loss of model intelligence.

For a closer match to the previous arithmetic, the optional [BF16 attention patch](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/nano-bf16-attention.patch) keeps the FP8 cache and changes the prompt calculation. It reproduced all 102 reference distributions in a two-prompt diagnostic before the final cache fix. The patch is off by default and has no published speed claim.

One RTX 5090 and one CPU were tested. Windows, other CPUs and multi-GPU configurations were outside this run.

[Full validation report](mistral5-nano-5090/validation.md) · [Build and patch identities](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.1/source.json)

</details>

<details>
<summary><strong>Test hardware, clocks and compiler settings</strong></summary>

| Component | Configuration |
| --- | --- |
| CPU | AMD EPYC 4585PX · Zen 5 · 16 cores / 32 threads · 96 + 32 MiB L3 · one NUMA node |
| Board | ASUS ROG Crosshair X870E Apex · BIOS 2306 |
| Memory | V-Color 2 × 24 GiB · single rank · dual-channel DDR5-8400 |
| GPU | NVIDIA GeForce RTX 5090 · 32 GiB GDDR7 · SM 120 · PCIe 5.0 ×16 · 600 W limit |
| Storage | Intel Optane P5800X 1.6 TB · ext4 |
| Software | CachyOS · `7.4.0-1-cachyos-epyc` · NVIDIA 620.85.02 · CUDA 13.5.79 |
| Compiler | GCC 16.2.1 · CMake 3.31.6 · Ninja · Release · `120-real` |

### Clock offsets and host settings

These are the configured offsets on the test card. Actual clock rates vary with workload and power. The software does not change GPU settings.

| Domain | Clock offset | Voltage offset |
| --- | ---: | ---: |
| GPC | +247 MHz | −38 mV |
| XBAR | +392 MHz | −12 mV |
| SYS | +392 MHz | −10 mV |
| Memory | +6,000 MHz in driver units | Unchanged |

The host used SMT, AMD P-State EPP and the performance governor. The tested worker count leaves one physical core for coordination. The code checks the cache topology before using the split between the two CPU chiplets.

The profiled installation additionally targeted Zen 5 instructions, preferred 512-bit vectors and used LTO, GCC PGO and LLVM BOLT. In particular, its CPU expert layout can use compile-time AVX-512 features that neither public helper enables globally. No measurement isolates the contribution of the kernel, memory overclock or GPU offsets.

[Build instructions for PGO and BOLT](building.md#optional-host-optimizations)

</details>

<details>
<summary><strong>Contributors, original work and licenses</strong></summary>

Thank you to **Jesús Gulfo and the Basalt contributors**, **Mistral AI** and **synthetic0x**. This integration builds on work by zohaib-a-ahmed, RBozydar, MrRoza, MarrasFederico, TheDyXer, giveen, Pascal Börner, M4trixm4n, 7catdev, Noir-Lime, FalconDD and others. The [full credits](mistral5-nano-5090/credits.md) link each contribution to its original author and explain the adaptations.

[Software license](../LICENSE) · [Third-party notices](../THIRD_PARTY_LICENSES) · [Model terms](mistral5-nano-5090/weights.md#licenses)

</details>
