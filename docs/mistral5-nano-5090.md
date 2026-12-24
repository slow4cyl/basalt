> **Running AMD Zen 5? Enable the Zen 5 optimizations with `./build-nano --zen5`.**
> Use this on the EPYC 4585PX or another Zen 5 CPU with a compatible GCC. On other CPUs, or if you’re unsure, run `./build-nano`. Zen 5 tuning, PGO and BOLT are all **off by default**.

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/banner-phone.png">
  <img src="mistral5-nano-5090/images/banner-web.png" alt="Mistral 5 Nano MXFP4 MTP on one RTX 5090. The optional Zen 5 build command is ./build-nano --zen5.">
</picture>

[**Download the source kit**](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/basalt-nano-0.1.2.tar.gz) · [Checksums](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/SHA256SUMS) · [Get the weights](mistral5-nano-5090/weights.md) · [64K settings](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/nano-64k.json) · [1M settings](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/nano-1m.json)

## What changed in this preview

This is a **single RTX 5090 build of Basalt** for Mistral 5 Nano, a 95B mixture-of-experts model with about 7B active parameters per token. It runs the attention and part of the expert work on the card. System RAM holds the rest of the experts.

The biggest changes since [v0.1.1](https://github.com/slow4cyl/basalt/releases/tag/v0.1.1-mistral5-nano-5090) help when you paste a few hundred tokens, ask another question about a long document, or receive a malformed tool call. The update also frees memory on both sides of the PCIe link. **Long-form generation stayed about even** in the paired local service tests.

| Where you’ll notice it | What the engine does |
| --- | --- |
| Loading a large model | Packs dense tensors into one aligned allocation. Orders expert cache initialization before another CUDA stream reads it. |
| A short follow-up | Reuses transfer buffers for early layers and overlaps eligible CPU and GPU work. |
| A new question about an old document | Protects the system prompt boundary as checkpoints rotate and reuses eligible continuations. |
| Long chats and repeated text | Stores older suffix positions only after a key repeats. The measured CPU index fell from 104.00 to 40.44 MiB at 1,043,037 tokens. |
| Calling tools | Keeps literal markers as text, checks arguments before streaming a call and can retry a malformed nested call once. |

This preview follows the installed Nano branch. Its base is [Basalt `a6fe1b6`](https://github.com/jesdga95/basalt/commit/a6fe1b60616c838cd158c242befae42fd6df29f6). The engine reports `0.10.0`. The preview tag versions this fork separately. [PR #3678](https://github.com/jesdga95/basalt/pull/3678) tracks a separate port. The tests below compare build options and successive local versions. They don’t measure a gain over current upstream.

[Engine changes by subsystem](mistral5-nano-5090/changes.md) · [Compare previews](https://github.com/slow4cyl/basalt/compare/v0.1.1-mistral5-nano-5090...v0.1.2-mistral5-nano-5090) · [Patch against the pinned base](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/nano-engine.patch) · [Credits](mistral5-nano-5090/credits.md)

## Build and run

**Tested weights** · [synthetic0x’s NemoChonk Nano 95B A7B Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c), converted locally to a 55.15 GiB Basalt pack. It uses **MXFP4** routed experts, **MXFP8** projections and an embedded MTP drafter. FP8 here refers to the KV cache. Heretic changes model behavior relative to Mistral’s original checkpoint.

The kit contains source, settings, measurements and charts. Bring your own compatible `.basalt` pack. The [conversion instructions](mistral5-nano-5090/weights.md) include the exact revision, download commands, disk requirements, license links and pack checksum. For the original Mistral model, see the [stock pack instructions](../docs/models/mistral5.md#pack). Its outputs and speeds may differ.

**Build requirements** · Linux x86-64 with AVX2, FMA and F16C, an SM 120 GPU, CUDA 13 with cuBLAS and a compatible NVIDIA driver, GCC 13 or newer supported by your CUDA toolkit, CMake 3.24+, Ninja, Bash and Python 3. Use [uv](https://docs.astral.sh/uv/getting-started/installation/) for the API server. The measured host had 48 GiB RAM. Leave room for your OS and other processes.

~~~bash
release=https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090
curl -fLO "$release/basalt-nano-0.1.2.tar.gz" &&
curl -fLO "$release/SHA256SUMS" &&
grep '  basalt-nano-0[.]1[.]2[.]tar[.]gz$' SHA256SUMS | sha256sum --check - &&
tar -xzf basalt-nano-0.1.2.tar.gz &&
cd basalt-nano-0.1.2
~~~

Pick **one** build in a fresh source directory. Each writes `bin/basalt` and `bin/basalt-bench`. Use a separate extraction for each variant if comparing them.

~~~bash
./build-nano --zen5    # AMD Zen 5, including the EPYC 4585PX
~~~

~~~bash
./build-nano           # portable CPU defaults for supported x86-64 hosts
~~~

<details><summary>What Zen 5 tuning enables, and how to add PGO or BOLT</summary>

`--zen5` sets `-DBASALT_HOST_TUNE=znver5`. CMake checks for GCC support across C, C++ and the CUDA host compiler. This changes instruction scheduling with `-mtune=znver5`. It leaves the baseline CPU instruction set and runtime vector checks intact. Neither helper sets a global `-march`. If the compiler rejects `znver5`, use a compatible GCC or the portable command.

The helper defaults to eight build jobs. Use `JOBS=4 ./build-nano --zen5` to limit parallel compilation. For custom builds, start from the [helper’s CMake arguments](../build-nano) and use the [profile training instructions](../docs/building.md#optional-host-optimizations).

| Optional CMake setting | What it needs |
| --- | --- |
| `-DBASALT_HOST_TUNE=znver5` | A supported GCC and a Zen 5 target for scheduling |
| `-DBASALT_PGO=GENERATE` then `-DBASALT_PGO=USE` | Representative requests with the same compiler and build directory |
| `-DBASALT_BOLT=ON` | LLVM BOLT, its instrumentation runtime and a local training run |

All three work independently. The kit contains no machine-specific profiles.

</details>

### Start with 64K

Set the absolute path to your pack. The command writes a local config in the source root. The templates bind only to loopback. Both use 15 pool workers to match the tested CPU. On other CPUs, remove `pool-workers` from the model entry to let Basalt choose.

~~~bash
export PACK=/absolute/path/to/NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt
export BASALT_NANO_HEAD=1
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

## How fast are the two builds?

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/speed-phone.png">
  <img src="mistral5-nano-5090/images/speed-web.png" alt="Mean generation rates across two runs per build. Portable and Zen 5 reached 384.2 and 391.0 tok/s in conversation, 372.2 and 380.9 in prose, and 1,747.9 and 1,770.8 in structured output.">
</picture>

The Zen 5 build averaged **391.0 tok/s in conversation** and **380.9 tok/s in prose**. Portable averaged **384.2** and **372.2**. On the structured task the averages were **1,770.8** and **1,747.9**. The structured fixture repeats predictable patterns and accepts many more draft tokens. Use conversation and prose to estimate interactive writing speed.

Each cell averages two runs on the same card, in portable → Zen 5 → Zen 5 → portable order. The engine had 65,536 positions available. These were short prompts. Conversation and prose ran at temperature 0.6, top-p 0.95 and top-k 20 with a 1,200-token cap. The greedy structured task allowed up to 8,192 tokens. Output lengths and draft acceptance varied even with seed 1. Two runs per build give a practical comparison with substantial uncertainty, particularly in prose.

<details><summary>Repeat the benchmark and inspect all four runs</summary>

Stop the server first. Run from the source root with `PACK` set as above. Use a new log directory for each pass.

~~~bash
export BASALT_NANO_HEAD=1
bin/basalt-bench --engine bin/basalt --model "$PACK" \
  --gpu 0 --spec 4 --seed 1 -t conv,struct,prose --logs ./nano-logs -o json -- \
  --kv fp8 --max-context 65536 --max-running 1 --expert-cache auto --pool-workers 15
~~~

| Order | Build | Conversation tok/s | Prose tok/s | Structured tok/s |
| ---: | --- | ---: | ---: | ---: |
| 1 | Portable | 387.147 | 370.210 | 1,763.960 |
| 2 | Zen 5 | 389.118 | 390.701 | 1,773.670 |
| 3 | Zen 5 | 392.850 | 371.056 | 1,767.940 |
| 4 | Portable | 381.352 | 374.218 | 1,731.810 |

[Run data](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/benchmarks.json) includes the reported times, token counts, finish reasons, draft acceptance, cache hits and verification widths. Automatic placement found 8,004 GPU expert slots and no file-only experts on every run. The compatible output head reported `in-place filter with native verification`.

</details>

## What happens as context fills?

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/context-phone.png">
  <img src="mistral5-nano-5090/images/context-web.png" alt="Synthetic context sweep on Zen 5. At 1,024 input tokens, chat and prose reached 334.29 and 429.67 tok/s. At 1,047,552 they reached 287.93 and 286.26 tok/s. One greedy 256-token reply per task and length. Repeated filler can affect draft acceptance.">
</picture>

At **524,288 input tokens** the engine generated **310.45 tok/s** on the conversation task and **314.11** on prose. At **1,047,552 input tokens**, the rates were **287.93** and **286.26 tok/s**.

This sweep used the public **Zen 5** build with the 1M profile. The engine saw each conversation and prose question once at each length, with repeated prefill text inserted before the question. The last input leaves 1,024 positions available in the 1,048,576-token window.

Reading each near-million-token prompt took about **76.3 seconds** before generation. After the first request, every prompt reused 992 tokens. The chart counts generation only, including any reasoning. Each reply used greedy decoding with a 256-token limit. Repeated input can change how often the drafter succeeds. Real documents, tool results and sampling can produce a different curve. The first request started cold, and the engine stayed loaded for the others.

[All 18 observations](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/context.csv) · [Exact test script](mistral5-nano-5090/context.py)

<details><summary>See the numbers and repeat the sweep</summary>

| Input tokens | Conversation tok/s | Prose tok/s | Drafts accepted, conversation / prose |
| ---: | ---: | ---: | ---: |
| 1,024 | 334.29 | 429.67 | 52.8% / 53.6% |
| 8,192 | 379.65 | 406.93 | 57.3% / 54.6% |
| 32,768 | 396.78 | 394.64 | 61.3% / 54.2% |
| 65,536 | 391.26 | 396.90 | 58.6% / 51.1% |
| 131,072 | 386.71 | 380.27 | 64.5% / 61.1% |
| 262,144 | 367.03 | 369.46 | 62.0% / 53.9% |
| 524,288 | 310.45 | 314.11 | 57.5% / 56.5% |
| 786,432 | 301.07 | 292.37 | 59.6% / 56.9% |
| 1,047,552 | 287.93 | 286.26 | 59.3% / 59.4% |

Run from the source root after stopping the server. Use the same `PACK` path as above. This loads the model once and runs the tasks sequentially. The CSV includes prefill time, prefix reuse, generated token counts, draft acceptance counts and stop reasons.

~~~bash
python3 docs/mistral5-nano-5090/context.py "$PACK" > context.csv
~~~

</details>

## What stays in VRAM?

**The live KV cache is on the GPU.** As you allow more context, the engine has less space for experts. It keeps more of them in system RAM. A parked conversation can also use RAM. The two profiles below used the same weight pack.

| Observed on this 5090 | 64K benchmark | 1M context sweep |
| --- | ---: | ---: |
| Total available positions | 65,536 | 1,048,576 |
| GPU KV pool | 598 MiB | 6,733 MiB |
| Permanent GPU experts per layer | 238 | 163 |
| RAM experts per layer | 274 | 349 |
| GPU expert slots with prompt scratch free | 8,004 | 5,974 |
| Expert weights in RAM | 24.7 GiB | 31.5 GiB |
| File-only experts | 0 | 0 |
| VRAM reserve | 512 MiB | 798 MiB |

The extra GPU slots borrow idle prompt space. They disappear when the prompt kernels need that space. Automatic placement varies with available memory. Check the engine log for `expert homes`, `VRAM expert tier` and `KV pool`.

The 1M profile requests a 4,096 MiB host RAM reserve and sets a 304 MiB checkpoint pool with nine prompt checkpoints and a 256-token root threshold. Up to ten parked chats share 2,560 MiB with a minimum free RAM setting of 6,144 MiB. Ten slots do not guarantee ten full histories.

**Why 798 MiB?** During development the original 512 MiB reserve let the updated allocator fit 6,061 slots. That changed where some experts ran, and 134 of 1,733 top-token choices changed on a replay. A reserve of 798 MiB restored 5,974 slots on this card. If you are comparing builds, match placement as well as seeds.

## How the installed service changed

The next four figures come from **two local, profiled builds** on December 23. Both used machine-specific instructions, GCC profile-guided optimization and LLVM BOLT. These tests help explain the changes carried into this preview. The public build commands above use a different CPU configuration. No timings here compare against upstream Basalt.

### Short scripted requests

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/latency-phone.png">
  <img src="mistral5-nano-5090/images/latency-web.png" alt="The updated profiled build showed visible text sooner on 13 of 16 paired short requests. Median time saved was 3.19 ms per pair. Three requests took longer.">
</picture>

With 416–915 new input tokens, **13 of 16 replies showed visible text sooner**. The median saving across matched pairs was 3.19 ms, with 196.64 ms saved in total. Six requests with a cached prefix accounted for 129.02 ms. Three replies took longer.

### Memory

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/memory-phone.png">
  <img src="mistral5-nano-5090/images/memory-web.png" alt="The CPU suffix index fell from 104.00 to 40.44 MiB after 1,043,037 tokens. Peak index size fell from 153.00 to 57.44 MiB. Peak VRAM sampled in a separate session fell from 31,964 to 31,680 MiB.">
</picture>

At 1,043,037 tokens, storing older positions only for repeated keys saved **63.56 MiB** in the CPU suffix index. Both implementations returned the same proposals across 32,595 lookups. Separately, peak sampled VRAM fell **284 MiB** across the service workload. The VRAM comparison includes the change in memory reserve.

### Reading a million tokens

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/prefill-phone.png">
  <img src="mistral5-nano-5090/images/prefill-web.png" alt="Cumulative reading time in one uncached prompt replay rose from 1.34 s at 32,768 tokens to 54.185 s at 1,043,037 tokens. The updated profiled build averaged 19,250 input tokens per second with 4,292 fixed expert slots.">
</picture>

A separate replay read **1,043,037 tokens in 54.185 s** with prompt caching off and 4,292 fixed GPU expert slots. Each point is a milestone in that single read. The next 46 forced scores matched the previous build. This measures input processing. The fixed placement, prompt, CPU build and read schedule differ from the public context sweep above. Neither test grades recall over a million tokens.

### Chat and prose with reasoning

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/service-phone.png">
  <img src="mistral5-nano-5090/images/service-web.png" alt="Across 20 sampled replies on the updated profiled build, 57,628 of 65,888 generated tokens were reasoning. Median time to the first streamed text was 60.6 ms and to the first visible answer text was 5.854 s.">
</picture>

Across ten chats and ten prose prompts the updated service averaged **509.7 tok/s for chat** and **582.3 for prose**. The combined rate moved from 558.2 to 556.3 tok/s. These requests used unseeded sampling and generated much longer replies than the release fixtures. Reasoning accounted for 87.5% of the output. A reader waiting for an answer saw a median of **5.85 seconds** to the first visible text.

[Full paired results and limitations](mistral5-nano-5090/history.md) · [Historical data](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/measurements.json)

## What changed inside Basalt

| Area | How it works |
| --- | --- |
| Drafting and verification | `--spec 4` includes the anchor and up to three MTP proposals. Repeated text can use a separate lookup path with verification windows up to 32 positions. The target model checks proposals. |
| GPU kernels | MXFP4 expert reads, MXFP8 projections, tiled prompt work, parallel routing and sparse attention selection target the one-card workload. Eligible output candidates pass through the native verifier. |
| CPU execution | Runtime CPU checks select available vector code. The mixed prompt path can split small expert groups between the CPU and GPU, with scheduling based on measured worker time. |
| Prompt reuse | The engine can save the last prompt row, retain checkpoints for edits and overlap expert transfers with other work. It checks eligibility and the matching prefix before reuse. |
| Tools and chat | The server preserves literal markers, validates tool arguments before exposing calls and honors requests to disable parallel tool use when grammar is enabled. |

The [implementation guide](mistral5-nano-5090/changes.md) walks through individual source files, thresholds, fallbacks, scheduling, cache ownership, image support and which paths need a particular CPU or GPU layout. The [complete patch](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/nano-engine.patch) covers the tested code and helper against the pinned upstream base. The tag adds release documentation, charts, data and reproduction scripts.

## Correctness and limits

- **Public source** · Both builds passed 18 CPU tests, 12 GPU tests and the AVX-512 isolation check. Each matched the installed engine on all 768 greedy token IDs over three 256-token fixtures using fixed placement. The Python suite passed all 122 selected tests and 309 subtests. Both server profiles answered a local API request.
- **Historical precision** · All 3,327 forced rows matched the previous profiled engine byte for byte. Mean and maximum KL divergence were **0 nats** on those rows. Both used the same quantized weights and FP8 KV. This comparison cannot measure quantization loss against BF16.
- **Scope** · One Linux host, one RTX 5090 and one running text request. No Windows, multi-GPU, other-CPU or fresh vision performance claims. The test suite covers selected paths. Different expert placement, prompts, seeds and compiler options can change output. The preview omits a trial that changed three warm top choices.

[Reproduction notes, test names and build identities](mistral5-nano-5090/validation.md) · [Release manifest](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/source.json)

## Test system

| Component | Configuration |
| --- | --- |
| CPU | AMD EPYC 4585PX · Zen 5 · 16 cores / 32 threads · 96 + 32 MiB L3 · one NUMA node |
| Board | ASUS ROG Crosshair X870E Apex · BIOS 2306 |
| Memory | V-Color 2 × 24 GiB · single rank · dual-channel DDR5-8400 |
| GPU | NVIDIA GeForce RTX 5090 · 32 GiB GDDR7 · SM 120 · PCIe 5.0 ×16 · 600 W limit |
| Storage | Intel Optane P5800X 1.6 TB · ext4 |
| Software | CachyOS · `7.4.0-1-cachyos-epyc` · NVIDIA 620.85.02 · CUDA 13.5.79 |
| Compiler | GCC 16.2.1 · CMake 3.31.6 · Ninja · Release · `120-real` |

<details><summary>GPU clock and voltage offsets, Linux and compiler settings</summary>

These are the configured offsets on the test card. Actual clock rates vary with workload and power. The software does not change GPU settings.

| Domain | Clock offset | Voltage offset |
| --- | ---: | ---: |
| GPC | +247 MHz | −38 mV |
| XBAR | +392 MHz | −12 mV |
| SYS | +392 MHz | −10 mV |
| Memory | +6,000 MHz in driver units | Unchanged |

The host used SMT, AMD P-State EPP and the performance governor. The tested worker count leaves one physical core for coordination. The code checks the cache topology before using the split between the two CPU chiplets.

The profiled installation additionally targeted Zen 5 instructions, preferred 512-bit vectors and used LTO, GCC PGO and LLVM BOLT. In particular, its CPU expert layout can use compile-time AVX-512 features that neither public helper enables globally. No measurement isolates the contribution of the kernel, memory overclock or GPU offsets.

</details>

## Credits

Thanks to **Jesús Gulfo and the [Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors)** for the engine, Mistral for Nano, and synthetic0x for the Heretic checkpoint. This update adapts work by [zohaib-a-ahmed](https://github.com/jesdga95/basalt/pull/4327), [RBozydar](https://github.com/jesdga95/basalt/pull/4329), [MrRoza](https://github.com/jesdga95/basalt/pull/4271), [shear99](https://github.com/jesdga95/basalt/pull/3594), [giveen](https://github.com/jesdga95/basalt/pull/3369), [MarrasFederico](https://github.com/jesdga95/basalt/pull/4334), [TheDyXer](https://github.com/jesdga95/basalt/pull/4281), stondo and hvboq.

The GPU work also draws on **7catdev’s BasaltTP**, Pascal Börner’s selection algorithm and earlier contributions from Noir-Lime, M4trixm4n, GautamtmD and others. The [full credits](mistral5-nano-5090/credits.md) map each change to its source, including the earlier previews. The figures use Basalt’s mark and the bundled [Geist fonts](../serve/web/fonts/OFL.txt).

[Software license](../LICENSE) · [Third-party notices](../THIRD_PARTY_LICENSES) · [Model terms and conversion](mistral5-nano-5090/weights.md#licenses)
