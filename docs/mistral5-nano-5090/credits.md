# Credits and source history

[RTX 5090 guide](../mistral5-nano-5090.md) · [Weights](weights.md) · [Engine changes](changes.md)

Thank you to [Jesús Gulfo (jesdga95)](https://github.com/jesdga95) and the
[Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) for the inference engine,
the Nano implementation, the converter, the server and the tools used to check this work.

We started with [the official Basalt v0.11.0 release](https://github.com/jesdga95/basalt/releases/tag/v0.11.0).
The original single-card integration draws on [slow4cyl’s #3678](https://github.com/jesdga95/basalt/pull/3678)
at [4f771b38e](https://github.com/jesdga95/basalt/commit/4f771b38e3fde1936a4fa801ea85b976f0b92360).
The links below identify original contributions, adaptations and design influences.

The [single-request memory fix](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/74085edc1dbf4ee716975ddc4f1174fd64d7688d) adapts [slow4cyl’s #4112](https://github.com/jesdga95/basalt/pull/4112) to Basalt 0.11’s separate draft and routed expert copies.

[Preview 2’s short-window changes](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8) build on the existing Basalt mixer, expert ring and MXFP8 scoring code. The verification head also draws on [7catdev’s shared MXFP8 head work](https://github.com/jesdga95/basalt/commit/f29060c23361401b55d375403ea67136e68a6bde) and the single-card work credited below.

## Shared work with upstream

The [Christmas engine](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) and the [upstream comparison build](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) share several ideas. The [change log](changes.md) describes where the implementations differ.

- **slow4cyl and 7catdev** contributed upstream [filtering during sparse key scoring](https://github.com/jesdga95/basalt/commit/d79b282da88d4b891a9a76dcb2dc4430de49fa29) and [grouping four query panels](https://github.com/jesdga95/basalt/commit/5bb7dcc21616e212e8b0c3fd1c89dbdcecfbfa51). The sampling design draws on [7catdev’s #3827](https://github.com/jesdga95/basalt/pull/3827).
- **slow4cyl and archafton** contributed upstream [temporary expert copies and their reclamation](https://github.com/jesdga95/basalt/commit/4588f4da7bf817cacf25775183fdb0058450290f).
- **slow4cyl** contributed upstream [opt-in checkpoints for document edits](https://github.com/jesdga95/basalt/commit/1e2c94fd58e6eba8bf88d1b9894cf7ff411a4871). The Christmas engine has a separate policy for plain-text requests.

## Model and conversion

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Mistral 5 Nano
  Preview, including its tokenizer, vision tower and multi-token prediction block.
  [jesdga](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) publishes the stock Basalt conversion.
- The measured pack was a local conversion of
  [synthetic0x’s Heretic checkpoint at 10de1c68](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c)
  using [Basalt at d2028fcb](https://github.com/jesdga95/basalt/commit/d2028fcb863f09a668ece90dad193a2fd0f1f2c4).
  Heretic is a community modification of Nano. The stock pack and other conversions can produce different results.
- See the [conversion guide](weights.md) for the pack checksum. Model weights are separate. See the [original model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
  and [Heretic model card](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md).

## Contributions carried forward from Preview 2

| Contributor and source | Where the work appears |
| --- | --- |
| [zohaib-a-ahmed #4327](https://github.com/jesdga95/basalt/pull/4327) | Allocate older suffix positions only for repeated keys. |
| [RBozydar #4329](https://github.com/jesdga95/basalt/pull/4329) and [#4330](https://github.com/jesdga95/basalt/pull/4330) | Pack dense tensors into a single aligned allocation and share staging space on short reads. The staging adaptation starts from [d3525677](https://github.com/jesdga95/basalt/commit/d352567771dd0e138846e0219328253b0d391355). This fork keeps two early transfer regions and limits reuse of the third retained layer to prompt transfers. |
| [MrRoza #4271](https://github.com/jesdga95/basalt/pull/4271) | Finish clearing the expert cache before another CUDA stream can read it. |
| [shear99 #3594](https://github.com/jesdga95/basalt/pull/3594) and [giveen #3369](https://github.com/jesdga95/basalt/pull/3369) | Drop truncated calls and validate complete arguments before sending any tool events. |
| [stondo 7cf4cdea](https://github.com/jesdga95/basalt/commit/7cf4cdeaf68eb4796e11df91b49e33ade3c54faa) and [hvboq 40b513b8](https://github.com/jesdga95/basalt/commit/40b513b8b9b7c127f9ea6826efb35002a9b392d9) | Let the model dialect identify control tokens and clear log probabilities for discarded calls. |
| [MarrasFederico #4132](https://github.com/jesdga95/basalt/pull/4132) and [#4334](https://github.com/jesdga95/basalt/pull/4334) | Detect a tool header inside malformed arguments and allow one bounded retry. |
| [TheDyXer #4281](https://github.com/jesdga95/basalt/pull/4281) | Pass the Messages request to disable parallel tool use through to the grammar. |
| [slow4cyl #4314](https://github.com/jesdga95/basalt/pull/4314) and [94915bb9](https://github.com/jesdga95/basalt/commit/94915bb9f132ca516f9dc7b94e8486c2080f4748) | Propose regular rows in the slot server and protect the full system boundary when rotating checkpoints. The later direct-path extension in #4314 is separate. |
| [M4trixm4n #3508](https://github.com/jesdga95/basalt/pull/3508), [boernerpascal and M4trixm4n #4079](https://github.com/jesdga95/basalt/pull/4079) | Two-stage MXFP8 verification head. The base implementation ships in 0.11.0. Preview 2 changes how the single-card rescore work is distributed. |
| [giveen #4126](https://github.com/jesdga95/basalt/pull/4126) | Correct zero proxy steps and preserve radix ranks before selection. |
| [boernerpascal 47594035](https://github.com/jesdga95/basalt/commit/47594035629cc3073cafcf865a4cc1d6b95b1af7) | Synchronize the sampled top-K count reset and test the exact-cutoff case. |

## Kernel and serving history

### GPU kernels and memory

- **7catdev** contributed [single-GPU work in #3827](https://github.com/jesdga95/basalt/pull/3827).
  Earlier single-GPU work drew on BasaltTP’s [paired TMA projections](https://github.com/7catdev/BasaltTP/commit/6d500ed60558bd6aa2f07c6755a5fdefe583edcc)
  and [stable expert routing](https://github.com/7catdev/BasaltTP/commit/74cb9f135ad4029e1d60bad80eac12fc3fb8fed3).
  The [sampled cutoff](https://github.com/7catdev/BasaltTP/commit/9e469c878d5b1d2e750702bdedf2cfaa6b221e5c)
  and [spare KV space](https://github.com/7catdev/BasaltTP/commit/607bf38ec7d8245e8583d945c69632477e580993)
  informed the long-prompt design here.
- **Noir-Lime** developed [wide index scoring #3373](https://github.com/jesdga95/basalt/pull/3373),
  [two-pass selection #3429](https://github.com/jesdga95/basalt/pull/3429) and
  [direct histogram updates and read-ahead #3443](https://github.com/jesdga95/basalt/pull/3443).
  [boernerpascal #4095](https://github.com/jesdga95/basalt/pull/4095) supplied the cutoff strategy
  [adapted in v0.1.1](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/cb2e03f4db32244fcf2b48b778043366a9c3a8df)
  for one to four verification rows.
- [woodsonl #3783](https://github.com/jesdga95/basalt/pull/3783) informed the four-warp DeltaProduct scan.
  [iggerask 21b97319](https://github.com/jesdga95/basalt/commit/21b97319750696a081b9d7c96646cd06810f826a)
  fixed the empty expert group check before GPU copies.
- [Amekn #3308](https://github.com/jesdga95/basalt/pull/3308) and
  [njetty #3748](https://github.com/jesdga95/basalt/pull/3748) contributed memory recovery for prompts,
  vision and KV growth. [giveen #3578](https://github.com/jesdga95/basalt/pull/3578) checked CUDA pinning
  before batching host expert transfers.

### Drafting, input and scheduling

- [jesdga95 #3741](https://github.com/jesdga95/basalt/pull/3741) addressed longer greedy verification
  and temporary expert copies. [hagudelom #3745](https://github.com/jesdga95/basalt/pull/3745) refined
  how the draft policy looks up measured window costs.
- [T910317 #3714](https://github.com/jesdga95/basalt/pull/3714) joined adjacent text runs in one pass.
  [GautamtmD #3668](https://github.com/jesdga95/basalt/pull/3668) explored mixed image
  and text chunks in earlier work. This tag uses the upstream image grid. [FalconDD #3375](https://github.com/jesdga95/basalt/pull/3375) developed image
  encoder streaming, adapted here for Nano following [StevenPereiraCS’s request](https://github.com/jesdga95/basalt/issues/3823).
- Useful design references include [M4trixm4n #3406](https://github.com/jesdga95/basalt/pull/3406)
  on sparse CPU expert products, [Noir-Lime #3279](https://github.com/jesdga95/basalt/pull/3279)
  on repacking activations, and [bvisible #3453](https://github.com/jesdga95/basalt/pull/3453) and
  [robatum #4028](https://github.com/jesdga95/basalt/pull/4028) on splitting short prompt work
  between CPU and GPU. This fork has its own layout, transfer schedule and dispatch conditions.

## Integration and notices

[slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this single-card integration, including local
kernel selection, expert placement and transfer policies, checkpoint handling, verification scheduling,
and the measurements with the Heretic pack. The [host build options #3861](https://github.com/jesdga95/basalt/pull/3861) and
[router test work #3944](https://github.com/jesdga95/basalt/pull/3944) predate this release.

- See the [Basalt MIT license](../../LICENSE), [third-party notices](../../THIRD_PARTY_LICENSES)
  and [upstream credits](https://github.com/jesdga95/basalt/blob/14a54d72362ff3c92d15acc19fd3054cf20bc3b6/README.md#credits)
  for Strata, Infernix, ggml, llama.cpp, NInfer and other dependencies.
- The [short-window preparation code](../../src/models/mistral5/kernels/gdp_window.cuh) adapts the ggml authors’ FP32 activation matrix-vector implementation from [llama.cpp at 3cf03257](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda). The source file retains the MIT copyright and license.
- [Prompt projection code](../../src/prefill/mx8_dense.cu) credits
  [NInfer](https://github.com/Neroued/ninfer). See also [BasaltTP’s license](https://github.com/7catdev/BasaltTP/blob/607bf38ec7d8245e8583d945c69632477e580993/LICENSE)
  for the original kernel work.
- The repository includes the [Basalt mark](../../assets/basalt-mark.svg) and
  [Geist](https://github.com/vercel/geist-font). See the [bundled font license](../../serve/web/fonts/OFL.txt).

## Christmas Edition

- The [engine history](https://github.com/slow4cyl/basalt-zen5-5090-nano/compare/21ad71dc9f...104b9ae258) records the three new local revisions. The [change log](changes.md) distinguishes them from work that also shipped upstream.
- [Basalt’s Nano benchmark fixtures](https://github.com/jesdga95/basalt/tree/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/data/bench/mistral5) provided the conversation, prose, structured and prompt inputs. The server study continues the [Preview 2 protocol](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-nano-mxfp4-5090.2). The [method](serving.md) explains the new measurements.
- The build uses [GCC](https://gcc.gnu.org/), [CMake](https://cmake.org/), [Ninja](https://ninja-build.org/) and the [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit). [LLVM BOLT](https://github.com/llvm/llvm-project/tree/main/bolt) provided the optional post-link optimization.
- The plotting scripts use [Pillow](https://python-pillow.org/) and [FreeType](https://freetype.org/). The benchmark plots use [Geist and Geist Mono](https://github.com/vercel/geist-font), copyright 2024 The Geist Project Authors, under the [SIL Open Font License 1.1](../../serve/web/fonts/OFL.txt). The plotting scripts render the recorded measurements.
- The Christmas cover illustration was generated with OpenAI image generation for this release. OpenAI Codex assisted with engineering, benchmarking and release preparation.

## Christmas update · R4

The [R4 changes](r4.md) adapt these contributions to the single-card Nano code. The links identify the source revision for each change, including the first CUDA commit from #4561. The memory policy uses the live free-memory check from #4290 and retains the existing budget for prompt processing.

| Upstream proposal | Contributors | Source | Changes in this fork |
| --- | --- | --- | --- |
| [#4571](https://github.com/jesdga95/basalt/pull/4571) | [danielc852](https://github.com/danielc852), [redrumrider](https://github.com/redrumrider) | [`119c4e8965`](https://github.com/jesdga95/basalt/commit/119c4e8965cf9108e4a12424c80ae3a8064bd8ac) | [UTF-8 tool markers](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/46cbd0dd90de1e47e92575edd6af7218307ab188) |
| [#4470](https://github.com/jesdga95/basalt/pull/4470) | [Noir-Lime](https://github.com/Noir-Lime) | [`29550836f0`](https://github.com/jesdga95/basalt/commit/29550836f0ca9edefb9f797805ef57405de1c4e6) | [Streaming burst handling](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/fe5daf129eddac07c9c3b8acaa1e335a5145b124) |
| [#4561](https://github.com/jesdga95/basalt/pull/4561) | [Noir-Lime](https://github.com/Noir-Lime) | [`17776a6f8c`](https://github.com/jesdga95/basalt/commit/17776a6f8ced955b11ee28f4b34b7915eb372533) | [FP8 scoring pipeline for full 256K bucket panels](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/7082cf238b0337245900f9ce2bf2a54268b1be32) |
| [#4576](https://github.com/jesdga95/basalt/pull/4576) | [danielc852](https://github.com/danielc852), [redrumrider](https://github.com/redrumrider) | [`ec616b435c`](https://github.com/jesdga95/basalt/commit/ec616b435cb8f9f1a9df8e8b868ae68bee5310b7) | [Rejected tool text recovery](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/66e0997619196e5f0e8e0add0f189ca15ef604bb) |
| [#4581](https://github.com/jesdga95/basalt/pull/4581) | [itsmikeybee](https://github.com/itsmikeybee) | [`8928adfcda`](https://github.com/jesdga95/basalt/commit/8928adfcda59a8bca64dae77798b43305196265b) | [Restore FP8 expert copies under VRAM pressure](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/e265e9ed55af5d9a73c3c208eb5e769704004f06) |
| [#4290](https://github.com/jesdga95/basalt/pull/4290) | [hvboq](https://github.com/hvboq) | [`29c2bc03f3`](https://github.com/jesdga95/basalt/commit/29c2bc03f36d927b29a644beccef7eb0011a53c3) | [Live free-memory check only](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/e265e9ed55af5d9a73c3c208eb5e769704004f06) |

[slow4cyl](https://github.com/slow4cyl) integrated the changes with assistance from OpenAI Codex. The R4 source archive includes a [machine-readable credit list](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.4/tools/nano-5090/revision.json), the [Basalt MIT license](../../LICENSE) and the [third-party notices](../../THIRD_PARTY_LICENSES). Both R4 update patches include these contributor and source references.

## Combined Nano changes after R4

The [R5 release](r5.md) includes a [machine-readable credit list](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/8a493d54f1e1345b06df9ba516a2af56e94a9955/tools/nano-5090/revision.json). Both R5 upgrade patches carry contributor and source references. This work builds on [Christmas R4](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/32453104275d7f3660663404d1484ce74e970423) and the Basalt engine by [Jesús Gulfo](https://github.com/jesdga95) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors). The links below identify the revisions used here, even if a pull request changes later.

### Basalt pull requests

| Contributor | Original work and revisions | What Nano uses |
|---|---|---|
| [JacobME-oss](https://github.com/JacobME-oss) | [#4590](https://github.com/jesdga95/basalt/pull/4590) · [a4bf204387](https://github.com/jesdga95/basalt/commit/a4bf20438753dab57a07d6b1b4e749d618044b25) | Adjust how many tokens to copy at once for sampled and grammar-constrained replies. Track sampled and greedy results separately. Nano keeps R4’s trusted 16- and 32-row copies, forecasts and memory limits. |
| [Jay Rodge (jayrodge)](https://github.com/jayrodge) | [#4598](https://github.com/jesdga95/basalt/pull/4598) · [f17a9f4108](https://github.com/jesdga95/basalt/commit/f17a9f410892a797d25c480375319c639a466a86) · [265d5b4f39](https://github.com/jesdga95/basalt/commit/265d5b4f39be379df5eb5044d411e42ebc947624) | Check who owns a batch slot under the same lock used to release it. A delayed cancellation can no longer stop a request in a replacement worker. |
| [tabipsami](https://github.com/tabipsami) | [#4614](https://github.com/jesdga95/basalt/pull/4614) · [c9a44428fd](https://github.com/jesdga95/basalt/commit/c9a44428fddeb4bf595ba32bef80852fac62baf9) | Report the reused prefix in `/slots` during prompt processing as soon as the engine sends `RESUME`. The follow-up below covers fast reads. |
| [jamessmhong-droid](https://github.com/jamessmhong-droid), [redrumrider](https://github.com/redrumrider) and Claude Opus 5.6 | [#4616](https://github.com/jesdga95/basalt/pull/4616) · [185b79e70b](https://github.com/jesdga95/basalt/commit/185b79e70bf7dedf81dd49232fd29d3b56f89d77) | Check tool names against the tools offered for the request and reject repeated JSON argument keys, including nested keys. |
| [Antti Puurula (anttttti)](https://github.com/anttttti) | [#4622](https://github.com/jesdga95/basalt/pull/4622) · [5022ff144b](https://github.com/jesdga95/basalt/commit/5022ff144b890a003c4df301238d75a9524f1c5f) | If CUDA runs out of memory while instantiating the draft graph, release the failed graph, synchronize and run the draft directly. This fallback applies before launch. |

### Tool parser and regression tests

[redrumrider’s report and proposed patch in #4522](https://github.com/jesdga95/basalt/issues/4522) supplied the parser change, fixtures and initial regression cases for #4616. [jamessmhong-droid](https://github.com/jamessmhong-droid) extended those tests to nested and escaped duplicate keys and retry ordering, and updated the documentation.

[Dy_Xer (TheDyXer)](https://github.com/TheDyXer) established the rule that tool-shaped text stays text when the client offers no tools in [#4234](https://github.com/jesdga95/basalt/pull/4234). The [first patch](https://github.com/jesdga95/basalt/commit/88d892f57f31df38f98d06c71a6087e7acad3b00) covered other models. The [second patch](https://github.com/jesdga95/basalt/commit/256db135ed71acf5c3b49a673bc26eb3fe1d0cde) added the Mistral 5 behavior used here. Both the [upstream merge](https://github.com/jesdga95/basalt/commit/b134da3f143e53241d908f79bc790245f2bfe591) and #4616 credit Claude Opus 5.6 as co-author.

### Basalt Turbo and the tokenizer

- [iostream-dev](https://github.com/iostream-dev) published the [Basalt Turbo v0.11 implementation](https://github.com/iostream-dev/basalt-turbo-v0.11/commit/27d722d635f941cf09fa55e1a402cdcbd533ec52). Nano adapts its check before neural drafting. When the grammar accepts an entire eligible copy, the engine can skip a redundant draft. Nano keeps its 32-row limit.
- [huimengya’s basalt-5060ti-turbo](https://github.com/huimengya/basalt-5060ti-turbo) introduced the [single-byte tokenizer shortcut](https://github.com/huimengya/basalt-5060ti-turbo/commit/96aa668d6331ce0d61b275930b723e367c7636a4). That commit lists Codex as author. The [Turbo credits](https://github.com/iostream-dev/basalt-turbo-v0.11/blob/6cf8317b3d6c3410c28a5758ba8787e66fadfca1/CREDITS.md) trace the port to this source. Nano reserves output space for short proposals, looks up single bytes directly and appends a lone token without a range copy.

### Fork integration

[slow4cyl](https://github.com/slow4cyl) integrated and checked the changes for Mistral 5 Nano on one RTX 5090 with assistance from OpenAI Codex. The [combined commit](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/d0a61204ee1e85c17a0bf85e3394d01db6153887) records the source revisions and co-authors. A [follow-up to #4614](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/4b813b7854021d10264069b00a462543cc4e0af9) reports cached tokens immediately even when a fast read finishes without a progress update.

Basalt, [Basalt Turbo v0.11](https://github.com/iostream-dev/basalt-turbo-v0.11/blob/27d722d635f941cf09fa55e1a402cdcbd533ec52/LICENSE) and [basalt-5060ti-turbo](https://github.com/huimengya/basalt-5060ti-turbo/blob/96aa668d6331ce0d61b275930b723e367c7636a4/LICENSE) share the [MIT license](../../LICENSE), copyright © 2026 Jesús Gulfo. The [third-party notices](../../THIRD_PARTY_LICENSES) and the model and conversion credits above still apply.

## Christmas update · R6

[R6](r6.md) builds on [Christmas R5](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/8a493d54f1e1345b06df9ba516a2af56e94a9955). The [source comparison](https://github.com/slow4cyl/basalt-zen5-5090-nano/compare/8a493d54f1e1345b06df9ba516a2af56e94a9955...22a6ff8925d8b8e954d6c3dff24ba1c9d895bad2) and [credit list](../../tools/nano-5090/revision.json) identify the fork changes.

[James Zhao (Noir-Lime)](https://github.com/Noir-Lime) contributed both upstream designs.

- [#4626](https://github.com/jesdga95/basalt/pull/4626) inspired R6’s use of batched DeltaProduct scans on packed inputs for single-GPU prompt reads. [The original change](https://github.com/jesdga95/basalt/commit/9016845d1036ead1aafaecaf7940751804a74f79) and [the reviewed revision](https://github.com/jesdga95/basalt/commit/ef3b8251a656eb4d88da3c6d0c4e46044b10e37d) describe the Tensor Core approach tested in the fork.
- [#4624](https://github.com/jesdga95/basalt/pull/4624) introduced [the scheduling approach](https://github.com/jesdga95/basalt/commit/d487a3bedabc75138edfac011063ee21a177e970) for running routed experts alongside the scan on a separate CUDA stream. R6 applies it selectively to the group of experts ready to run.

R6 reuses [7catdev’s FP32 scan](https://github.com/jesdga95/basalt/commit/ef7e3307a407a29d22cd1e3f653662764305a16e) from two-GPU prefill. [The shared-memory fix](https://github.com/jesdga95/basalt/commit/e34cb6e80c006657e34489f17eb3e4ef4c19e798) tracks the launch setting separately for each warp count. [Giveen’s change in #4093](https://github.com/jesdga95/basalt/commit/dae133edc29ac8cc25c45cbfe15d6b6f3b25f02b) supports in-place updates of the recurrent state.

Three Tensor Core prototypes in this fork failed the [long-context quality checks](r6.md). The first used BF16, the second changed direct state accumulation and the third retained extra precision in the products. [7catdev’s output alignment check](https://github.com/jesdga95/basalt/commit/0c2f72b06caead9d18dd9e651fc098c1e2a8542a) applies to the earlier two-GPU Tensor Core path. R6 keeps the existing FP32 scan order.

[slow4cyl](https://github.com/slow4cyl) adapted [the single-card path](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/22a6ff8925d8b8e954d6c3dff24ba1c9d895bad2) with assistance from OpenAI Codex. It uses the existing 16-row FP32 kernel for all 24 heads on one RTX 5090. Prompt chunks split for checkpoint capture keep the existing scan.

The numerical comparison uses the [Basalt quality reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/0213ca223ffee2d55c5059f597eb51868a8d8585/mistral5-nano-preview) published by jesdga for [Mistral AI’s Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). See [Basalt’s quality suite](../precision/quality-suite.md#what-it-is) for the data sources and [the weight guide](weights.md) for synthetic0x’s Heretic checkpoint and conversion credits. The release includes measurements and a synthetic ledger generator. The reference files and weights remain separate downloads.
