# Mistral 5 Nano on Basalt 0.11.0 · MXFP4 MTP · RTX 5090 · Preview 2

**538 tok/s across 20 replies** · 501.3 in chat · 558.8 in prose

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/banner-phone.png">
  <img src="mistral5-nano-5090/images/banner-web.png" alt="Mistral 5 Nano on Basalt 0.11.0. MXFP4 weights with MTP on one RTX 5090. Zen 5 tuning is optional.">
</picture>

> **Using an AMD Zen 5 CPU?** Run `./build-nano --zen5`. On other supported CPUs, use `./build-nano`. Zen 5 tuning, PGO and BOLT are off by default.

[**Download source**](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/basalt-nano-0.11.0-5090.2.tar.gz) · [**Get the model**](mistral5-nano-5090/weights.md) · [64K config](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/nano-64k.json) · [1M config](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/nano-1m.json) · [Checksums](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/SHA256SUMS)

**Preview 2** targets Mistral 5 Nano on a single 32 GiB RTX 5090. The engine prioritizes frequently used experts for VRAM and CPU workers handle the rest in system RAM.

We tested [**Nano Heretic**](mistral5-nano-5090/weights.md#why-we-use-heretic) with a 600 W GPU limit, 48 GiB of RAM, PGO, BOLT and a 1M context limit. The prompts were short. The combined rate counts all 67,680 generated tokens, including reasoning, and excludes prompt time. The median wait for a visible answer was 6.6 seconds.

**Start with 64K** for everyday chat. Choose **1M** for long documents and tool results. Download the weights separately. [See the comparison with upstream Basalt](mistral5-nano-5090/upstream.md).

<details>
<summary><strong>Build and run Nano</strong></summary>

The measured model is [synthetic0x’s NemoChonk Nano 95B A7B Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c), converted locally to a 55.15 GiB Basalt pack. It uses **MXFP4** routed experts, **MXFP8** projections and an embedded MTP drafter. FP8 here refers to the KV cache. Heretic changes model behavior relative to Mistral’s original checkpoint.

Use a compatible `.basalt` pack or convert the checkpoint locally. The [conversion instructions](mistral5-nano-5090/weights.md) include the exact revision, download commands, disk requirements, license links and pack checksum. For the original Mistral model, see the [stock pack instructions](models/mistral5.md#pack). Its outputs and speeds may differ.

**Build requirements** · Linux x86-64 with AVX2, FMA and F16C, an SM 120 GPU, CUDA 13.0 or newer with cuBLAS and a compatible NVIDIA driver, GCC 13 or newer supported by your CUDA toolkit, CMake 3.24+, Ninja, Bash and Python 3.12–3.14. Use [uv](https://docs.astral.sh/uv/getting-started/installation/) for the API server. The measured host had 48 GiB RAM. Leave room for your OS and other processes.

~~~bash
release=https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2
curl -fLO "$release/basalt-nano-0.11.0-5090.2.tar.gz" &&
curl -fLO "$release/SHA256SUMS" &&
grep '  basalt-nano-0[.]11[.]0-5090[.]2[.]tar[.]gz$' SHA256SUMS | sha256sum --check - &&
tar -xzf basalt-nano-0.11.0-5090.2.tar.gz &&
cd basalt-nano-0.11.0-5090.2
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
<summary><strong>Why we use Heretic and how close it is to the original Nano</strong></summary>

**On 168 questions, Heretic got two more right than the original Nano at low reasoning effort and one fewer at high effort.** We chose it for fewer refusals while keeping Nano’s native MXFP4 experts, built-in speculative decoding and vision support.

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6) is the base model for [synthetic0x’s Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md). The publisher ran both on the same 168 MMLU-Pro questions in vLLM.

| Reasoning | Original correct | Heretic correct | Both right or both missed |
| --- | ---: | ---: | ---: |
| Low | 129/168 | 131/168 | 160/168 (95.2%) |
| High | 135/168 | 134/168 | 155/168 (92.3%) |

The [paired results](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/eval/release_gate.json) count a question as a match when both models got it right or both missed it. They could give different wrong answers. On a separate 24-prompt test across eight languages, the original declined 18 prompts at low effort and 19 at high. Heretic declined zero at either setting.

**How closely does Basalt reproduce the original?** In [upstream’s test of unmodified Nano](https://github.com/jesdga95/basalt/blob/14a54d72362ff3c92d15acc19fd3054cf20bc3b6/docs/precision/mistral5.md#quality-against-the-reference), Basalt and Mistral’s vLLM reference agreed on the most likely next token at **97.32%** of 491,059 positions.

Our own **2,234 exact matches** compare two Basalt builds using the same Heretic weights. We haven’t measured next-token agreement between this Heretic pack and the original. The small question set can’t establish equal ability across tasks.

[See which weights changed, what Basalt preserves and how the original pack compares with Mistral’s reference](mistral5-nano-5090/weights.md#why-we-use-heretic)

</details>

<details>
<summary><strong>Preview 2 vs upstream Basalt 0.11.0</strong></summary>

With automatic expert placement, the change in generation speed was **+51.6% for chat**, **+48.3% for prose** and **+35.0% for structured output**. With the same experts fixed on the GPU, chat changed by +8.4% and prose by +5.6%.

Both portable builds used one RTX 5090 with a 600 W limit, the same Nano Heretic weights, FP8 KV, `--spec 4` and a 1M context limit. The chart covers the entire fork relative to unmodified Basalt 0.11.0.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/upstream-phone.png">
  <img src="mistral5-nano-5090/images/upstream-web.png" alt="Upstream and Preview 2 generation and prompt reading speeds with automatic and fixed expert placement. The table gives measured rates and changes.">
</picture>

| Test | Upstream tok/s, auto | Preview 2 tok/s, auto | Change, auto | Change, fixed |
| --- | ---: | ---: | ---: | ---: |
| Chat | 308.0 | 466.9 | +51.6% | +8.4% |
| Prose | 324.8 | 481.6 | +48.3% | +5.6% |
| Structured output | 1,496.1 | 2,020.1 | +35.0% | +3.3% |
| Read 14,856 tokens | 22,156.9 | 21,960.2 | −0.9% | −2.8% |
| Read 59,331 tokens | 22,846.6 | 23,770.5 | +4.0% | +4.4% |

On automatic settings, upstream kept 143 permanent experts per layer on the GPU and Preview 2 kept 163. The fixed runs used 143 and the same upstream ranking on both sides. Freezing placement also disables promotions, so this comparison cannot isolate the effect of the extra GPU homes. None of the eight timed runs spilled experts to disk.

Each rate averages two runs per build. Small differences may reflect ordinary variation. These are `basalt-bench` fixtures. The headline uses different prompts and a locally profiled server.

[Exact commands and measurements](mistral5-nano-5090/upstream.md) · [All eight runs](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/upstream-runs.csv) · [Benchmark JSON](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/upstream-results.json)

</details>

<details>
<summary><strong>What changed since Preview 1</strong></summary>

This revision targets short verification steps in chat and prose. It schedules the CPU notification alongside GPU work, limits prefetching when few experts need RAM, combines two preparation kernels and distributes vocabulary rescoring across the RTX 5090.

| Workload | Preview 1 tok/s | Preview 2 tok/s | Change | Mean step, ms | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 491.8 | 501.3 | +1.9% | 4.033 → 3.946 | 1.983 → 1.978 |
| Prose | 550.0 | 558.8 | +1.6% | 4.168 → 4.071 | 2.293 → 2.275 |
| Combined | 528.5 | 538.2 | +1.8% | 4.117 → 4.025 | 2.176 → 2.166 |

These figures use the same 33 preliminary requests, one warm-up and 20 unseeded prompts per build. Both profiled servers used a 600 W GPU limit. The Preview 1 figures come from a run with the same warm-up as Preview 2. The original Preview 1 page used a fresh server.

The new build generated more tokens per second on 14 of 20 prompts. Its verification steps were shorter on 17. Median time to a visible answer rose from 5.24 to 6.55 seconds. The two runs generated different answers and different amounts of reasoning. Each build ran once. Resampling the 20 prompt pairs gave a range that includes zero throughput gain.

The separate seeded checks were mixed. Chat changed by +3.3%, prose by −1.7%, structured output by +0.8% and document answers by −3.5%. [See the test conditions and caveats](mistral5-nano-5090/validation.md).

[Six changed files](https://github.com/slow4cyl/basalt/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8) · [Implementation details](mistral5-nano-5090/changes.md) · [Measurements](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/measurements.json)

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
| Chat | 10 | 22,604 | 45.09 s | 501.3 | 53.8% | 2.92 s |
| Prose | 10 | 45,076 | 80.67 s | 558.8 | 59.8% | 8.42 s |
| Combined | 20 | 67,680 | 125.76 s | 538.2 | 57.8% | 6.55 s |

¹ Median time to the first non-whitespace answer text, including any preceding reasoning. The first text in the stream arrived after a median **80.2 ms**. Reasoning accounted for 87.5% of output tokens. Each throughput figure divides all generated tokens in that group by the sum of their decode times.

The client sent 33 editing and command checks and one warm-up before the timed set. It alternated chat and prose, reversing the order within each successive pair. The client supplied no seed. 0 of 20 replies reached the 6,144-token ceiling. All rates include reasoning. The median time to a visible answer covers 20 replies with answer text. Prompts ranged from 44 to 60 tokens.

### Seeded checks

The same server also ran a fixed-seed panel with a 1,792-token output limit. The limit ended 0 chat and 3 prose replies. Those shorter runs are listed separately.

| Workload | Replies | Output tokens | Decode | Tok/s | Drafts accepted | First answer¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 10 | 15,635 | 32.56 s | 480.1 | 49.5% | 2.86 s |
| Prose | 10 | 17,449 | 34.88 s | 500.3 | 52.3% | 2.96 s |
| Combined | 20 | 33,084 | 67.44 s | 490.6 | 51.0% | 2.90 s |

### Structured output, documents and tools

| Check | Outcome |
| --- | --- |
| Three JSON inventory requests | All 216 rows correct, 1,025.9 tok/s |
| Three document questions, 16,171 to 128,818 input tokens | All nine facts found, 542.5 tok/s |
| Tool calls | All three passed |
| Document edits and chat switching | All 13 answers correct. The last three returns reused 56,676, 0, 56,676 tokens. The middle return reread the entire prompt after a system-message edit. |

Repetitive JSON tends to yield more accepted drafts than conversational text. The chat and prose averages exclude these tasks.

[Request-level timings](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/measurements.json) · [Methods and limits](mistral5-nano-5090/validation.md)

</details>

<details>
<summary><strong>How speed changes from 1K to 1M input tokens</strong></summary>

At 524,288 input tokens the Zen 5 source build generated **354.7 tok/s in chat** and **343.4 in prose**. This test uses one greedy reply of up to 256 tokens per task and length. The questions follow repeated filler, which can affect draft acceptance. The chart measures generation after reading the prompt.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/context-phone.png">
  <img src="mistral5-nano-5090/images/context-web.png" alt="Measured generation and speculative acceptance at nine input lengths, listed in the table below.">
</picture>

| Input tokens | Chat tok/s | Prose tok/s | Drafts accepted, chat / prose |
| ---: | ---: | ---: | ---: |
| 1,024 | 369.89 | 451.90 | 45.2% / 49.6% |
| 8,192 | 454.71 | 463.43 | 62.3% / 52.3% |
| 32,768 | 418.64 | 417.62 | 58.7% / 52.8% |
| 65,536 | 399.81 | 448.02 | 54.8% / 56.8% |
| 131,072 | 410.72 | 401.82 | 54.4% / 54.3% |
| 262,144 | 389.18 | 414.24 | 53.6% / 60.4% |
| 524,288 | 354.72 | 343.44 | 53.8% / 53.3% |
| 786,432 | 332.99 | 319.52 | 54.1% / 56.4% |
| 1,047,552 | 291.07 | 274.53 | 59.4% / 59.4% |

Each labeled point is a separate input length. The final prompt leaves 1,024 positions for output within the 1,048,576-token limit. The test uses one warm engine, FP8 KV and `--spec 4`, without PGO or BOLT. Its fixed inputs differ from the conversational tests above.

[All 18 measurements](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/context.csv) · [Reproduction script](mistral5-nano-5090/context.py)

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

The 1M service reported **5,394 primary slots** and 7,589 total slots after the preliminary requests. The total includes temporary copies and the drafter. It can change as the engine reuses memory. Multiplying the permanent GPU count by the 28 target layers counts only their homes. CPU and GPU arithmetic can round differently. Match placement and KV format as well as sampling settings when comparing runs.

</details>

<details>
<summary><strong>Portable and Zen 5 builds compared on the same CPU</strong></summary>

Both builds ran the same three `basalt-bench` fixtures on the EPYC 4585PX. The chart shows the arithmetic mean of two runs per build in tok/s. The table lists every run in order. With Zen 5 tuning the measured changes were +0.1% for chat, +0.2% for prose and −1.9% for structured output. Two observations per build cannot establish a small gain.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/speed-phone.png">
  <img src="mistral5-nano-5090/images/speed-web.png" alt="Portable and Zen 5 throughput in tokens per second at a 65,536-token limit. Both use the same GPU and CPU.">
</picture>

| Run | Build | Chat | Prose | Structured |
| ---: | --- | ---: | ---: | ---: |
| 1 | Portable | 417.2 | 414.1 | 1,527.6 |
| 2 | Zen 5 | 419.8 | 410.3 | 1,457.1 |
| 3 | Zen 5 | 418.6 | 430.5 | 1,534.4 |
| 4 | Portable | 420.2 | 424.7 | 1,522.0 |

The benchmark uses short, fixed fixtures, seed 1, a 65,536-token limit, FP8 KV, automatic expert placement and `--spec 4`. Neither build used PGO or BOLT. This test changes the helper’s CPU setting. The upstream comparison above uses a 1M context limit.

[Benchmark data](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/benchmarks.json) · [Exact command](mistral5-nano-5090/validation.md#reproduce-the-build-comparison)

</details>

<details>
<summary><strong>What changed from upstream Basalt 0.11.0</strong></summary>

This preview starts from [Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0), commit [`14a54d7236`](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6). The measured engine is [`21ad71dc9f`](https://github.com/slow4cyl/basalt/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8). The base two-stage verification head and optional host build settings already ship upstream.

- **Verification** uses the new short-window preparation, transfer scheduling and vocabulary rescoring paths described above.
- **Long replies** can keep temporary expert copies when the KV cache grows, avoiding repeated transfers from RAM.
- **Short prompts** reuse transfer buffers and overlap eligible CPU and GPU work.
- **Long chats** preserve the system prefix and reuse eligible conversation checkpoints.
- **Repeated text** can use up to 32 verification positions. The ordinary MTP setting stays at four. A memory guard reduces the width when necessary.
- **Memory** uses a single aligned allocation for dense weights and stores older suffix positions only for repeated keys.
- **Tools** can recover once from a malformed nested call. The Messages API honors single-call requests.
- **Vision** can stream encoder weights from the model file to reduce pinned RAM use.

[Detailed changes by subsystem](mistral5-nano-5090/changes.md) · [All changed files](mistral5-nano-5090/files.md) · [Patch against v0.11.0](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/nano-engine.patch) · [Source manifest](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/source.json)

</details>

<details>
<summary><strong>Correctness checks and known limits</strong></summary>

**Preview 1 vs Preview 2.** Both used Nano Heretic with FP8 KV. On identical forced prefixes, 1,733 of 1,733 full distributions matched exactly under automatic placement (mean KLD 0 nats). With placement frozen, 501 of 501 matched (mean KLD 0 nats). The longest prompt contained 1,043,037 tokens.

These checks quantify a difference between two builds with the same weights. They cannot establish BF16 accuracy, predict how Heretic compares with stock Mistral or guarantee identical sampled replies. Native FP8 attention can diverge from other attention implementations on long inputs. The optional BF16 attention patch is separate from all measurements.

The [upstream comparison](mistral5-nano-5090/upstream.md) uses the portable builds. The profiled HTTP server has no matching upstream timing.

[Full validation report](mistral5-nano-5090/validation.md) · [Build and patch identities](https://github.com/slow4cyl/basalt/releases/download/v0.11.0-nano-mxfp4-5090.2/source.json)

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

Thank you to **Jesús Gulfo and the Basalt contributors**, **Mistral AI**, **synthetic0x** and **the ggml authors**. This integration builds on work by zohaib-a-ahmed, RBozydar, MrRoza, MarrasFederico, TheDyXer, giveen, Pascal Börner, M4trixm4n, 7catdev, Noir-Lime, FalconDD and others. The [full credits](mistral5-nano-5090/credits.md) link each contribution to its original author and explain the adaptations.

[Software license](../LICENSE) · [Third-party notices](../THIRD_PARTY_LICENSES) · [Model terms](mistral5-nano-5090/weights.md#licenses)

</details>
