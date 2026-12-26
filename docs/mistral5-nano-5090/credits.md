# Basalt Nano R9 credits

[Source ledger](r9-attributions.json) · [Previous release credits](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/mistral5-nano-5090/credits.md) · [Basalt license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/LICENSE) · [Third-party notices](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES)

[Jesús Gulfo](https://github.com/jesdga95) and the [Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine, Nano implementation, server, converter and test infrastructure. This fork starts from [Basalt v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6). [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains the Zen 5 and single-card RTX 5090 integration.

[Complete R6 credits in this archive](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/docs/mistral5-nano-5090/credits-r6.md) · [Release history](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/docs/mistral5-nano-5090/history.md)

## Changes since R6

The 13 PRs and the local timing test span 12 commits between [the R6 release](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/24fce2df61f2605dd8dfa214f5516491bdadd5fd) and the R9 code revision `c5be6658e4`. R7 and R8 were local builds. The source column links to the original contribution. The Nano column identifies the local integration. Where several changes share a commit, each source keeps its own credit.

### R7

| Contributor | Source | Contribution to Nano | Nano commit |
|---|---|---|---|
| James Zhao ([Noir-Lime](https://github.com/Noir-Lime)) | [#4681](https://github.com/jesdga95/basalt/pull/4681) · [`651374b592`](https://github.com/jesdga95/basalt/commit/651374b5922c068bc9567a47e5f4826804a83341) | Build the suffix index during eligible single-request prompt reads. Nano joins the worker before decoding and keeps a synchronous fallback. | `236b3de321` |
| James Zhao ([Noir-Lime](https://github.com/Noir-Lime)) | [#4463](https://github.com/jesdga95/basalt/pull/4463) · [`d7986c005c`](https://github.com/jesdga95/basalt/commit/d7986c005cd639420113533c413fd3c37627ad4e) … [`47b59d17f7`](https://github.com/jesdga95/basalt/commit/47b59d17f7855adf762b2724f4c57ac7a187d0f7) | Cache image conversation prefixes and serialized token IDs. Nano bounds this cache to two entries and retains its own video and slot handling. | `e15d8c0ed3` |
| [NektoDron](https://github.com/NektoDron) | [#4483](https://github.com/jesdga95/basalt/pull/4483) · [`2637181a3e`](https://github.com/jesdga95/basalt/commit/2637181a3edfade4d5bd51a7d80fbefadb15f953) … [`5ef9093684`](https://github.com/jesdga95/basalt/commit/5ef90936846e3a7f891f63d0d4944df8171ad46b) | Reuse an uploaded image by ID within the caller’s session. Includes API documentation and tests. | `37d3bca129` |
| [jemo19](https://github.com/jemo19) | [#4689](https://github.com/jesdga95/basalt/pull/4689) · [`663de9a2e0`](https://github.com/jesdga95/basalt/commit/663de9a2e034778b18c403e622838071e8e8eba5) … [`4c0b12dfbd`](https://github.com/jesdga95/basalt/commit/4c0b12dfbd337c85fe13b44de9e319d0bdf76f7b) | Extend image references to Responses and Messages token counting. | `37d3bca129` |
| [jemo19](https://github.com/jemo19) | [#4695](https://github.com/jesdga95/basalt/pull/4695) · [`d9ce9a3627`](https://github.com/jesdga95/basalt/commit/d9ce9a362773df8ac6d94a27f6ea3b645c09bcf2) … [`c27a381282`](https://github.com/jesdga95/basalt/commit/c27a38128283bd2c3780d2c1b6c0da8ddaa88be8) | Crop retained images in upright pixel coordinates. Nano applies its own request limits. | `37d3bca129` |
| Hamid Maadani ([21stcaveman](https://github.com/21stcaveman)) | [#4693](https://github.com/jesdga95/basalt/pull/4693) · [`031c5ed10b`](https://github.com/jesdga95/basalt/commit/031c5ed10b3ee7913830f61db57fab09a0b37324) | Report optional per-token timing in streaming Chat Completions. Nano waits for two tokens before reporting a rate. | `e612004bc3` |
| [slow4cyl](https://github.com/slow4cyl) | Local follow-up | Added a deterministic test for the first measured token interval and documented the streaming behavior. | `83e8a08c43` |

### R8

| Contributor | Source | Contribution to Nano | Nano commit |
|---|---|---|---|
| [shear99](https://github.com/shear99) | [#4727](https://github.com/jesdga95/basalt/pull/4727) · [`c860fc3ed1`](https://github.com/jesdga95/basalt/commit/c860fc3ed17176e919bfb23ebd945620ef7c4d98) | Keep the same image history when returned text has identical bytes but different token boundaries. Nano adapted the first revision of the proposal. | `3ff85178a7` |
| [hagudelom](https://github.com/hagudelom) | [#4793](https://github.com/jesdga95/basalt/pull/4793) · [`c942a060c4`](https://github.com/jesdga95/basalt/commit/c942a060c4e6c1c672db4075368177101a42d20f) | Match eligible parked RAM checkpoints, including their images. Nano adds checks for the local adapter and device state. | `350e3a6ce9` |

### R9

| Contributor | Source | Contribution to Nano | Nano commit |
|---|---|---|---|
| [benjamingothlund-star](https://github.com/benjamingothlund-star) and Claude Opus 5.6 | [#4818](https://github.com/jesdga95/basalt/pull/4818) · [`15456a5733`](https://github.com/jesdga95/basalt/commit/15456a5733047b535ca67877c1643a469eb77c92) | Keep the GIL during regex scans in the Python tokenizer. | `38e7320bed` |
| Federico Marras ([MarrasFederico](https://github.com/MarrasFederico)) | [#4820](https://github.com/jesdga95/basalt/pull/4820) · [`81dbe6548b`](https://github.com/jesdga95/basalt/commit/81dbe6548b4a194de5ea5e22ead9313282df7efe) | Include request timings in the final Responses API object for both streaming and ordinary requests. | `eee1bac815` |
| [jemo19](https://github.com/jemo19) | [#4821](https://github.com/jesdga95/basalt/pull/4821) · [`89242aa1b9`](https://github.com/jesdga95/basalt/commit/89242aa1b9552ed46810266511d4257971ef89c7) | Clean up conversation store test fixtures and check that their temporary directory is empty. | `1be22f4eb6` |
| Federico Marras ([MarrasFederico](https://github.com/MarrasFederico)) | [#4822](https://github.com/jesdga95/basalt/pull/4822) · [`c24ce51521`](https://github.com/jesdga95/basalt/commit/c24ce515217b0cc8967bb0e83fdf570894815b0e) | Identify engines that reject named media files. Nano retains its existing retry for missing images. | `411688db98` |
| [IVoyt](https://github.com/IVoyt) | [#4361](https://github.com/jesdga95/basalt/pull/4361) · [`82397f7b44`](https://github.com/jesdga95/basalt/commit/82397f7b446a179f115e5901a26a309fc2c16167) | Size the temporary image encoder allocation from the prepared picture. Nano uses the single-card change and tests the allowed grid sizes. | `c5be6658e4` |

### Release preparation

[slow4cyl](https://github.com/slow4cyl) with OpenAI Codex added the [OpenAPI description and test](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/b8fded2db0a836b86cde653cc2a679d930519d9f) in `b8fded2db0`. This is the final server revision. The native engine stays at `c5be6658e4`. The fork also prepared the profiles, comparison, packaging and documentation. The README model index comes from the [original Basalt table](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md#models).

### Reports and related contributions

- [soporte-defontsoft](https://github.com/soporte-defontsoft) [#3596](https://github.com/jesdga95/basalt/issues/3596) reported image history being read again. [MarrasFederico](https://github.com/MarrasFederico) [#4220](https://github.com/jesdga95/basalt/pull/4220) covered adding the first image. [fukc-gihtub](https://github.com/fukc-gihtub) [#3171](https://github.com/jesdga95/basalt/pull/3171) documented the position bound that the later work respects. These are the antecedents cited by shear99. The Nano adaptation of #4727 ends at [`c860fc3ed1`](https://github.com/jesdga95/basalt/commit/c860fc3ed17176e919bfb23ebd945620ef7c4d98).
- [hagudelom](https://github.com/hagudelom) wrote the [checkpoint implementation](https://github.com/jesdga95/basalt/commit/c942a060c4e6c1c672db4075368177101a42d20f) for #4793. [bhanuprasad14](https://github.com/bhanuprasad14) contributed the separate [Windows test allocation fix](https://github.com/jesdga95/basalt/commit/c901c868231147e289bec2578757ee801721bf74) at the PR tip. Nano kept its existing test harness. The ledger separates the two contributions.
- [vehystrix](https://github.com/vehystrix) [#4817](https://github.com/jesdga95/basalt/issues/4817) reported missing Responses timings. [rj5w86gwfv-cmd](https://github.com/rj5w86gwfv-cmd) [#4816](https://github.com/jesdga95/basalt/issues/4816) reported the image file error. [IVoyt](https://github.com/IVoyt) [#4353](https://github.com/jesdga95/basalt/issues/4353) documented the encoder memory problem. The #4361 port uses the single-GPU work. The later two-GPU reporting change remained upstream.
- [rhclayto](https://github.com/rhclayto) [#1220](https://github.com/jesdga95/basalt/issues/1220) is the original method-probe report referenced by an inherited handler comment that the fork shortened.

## Work carried forward

The [earlier credits](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/mistral5-nano-5090/credits.md) identify prior adaptations and design work. The ledger keeps the published R4–R6 entries and indexes the earlier references. The following groups describe how that work relates to Nano.

### Single-card work and scoring

| Area | Contributors and original work |
|---|---|
| Single-card integration, memory, builds and router tests | [slow4cyl](https://github.com/slow4cyl) [#3678](https://github.com/jesdga95/basalt/pull/3678) · [slow4cyl](https://github.com/slow4cyl) [#4112](https://github.com/jesdga95/basalt/pull/4112) · [slow4cyl](https://github.com/slow4cyl) [#3861](https://github.com/jesdga95/basalt/pull/3861) · [slow4cyl](https://github.com/slow4cyl) [#3944](https://github.com/jesdga95/basalt/pull/3944) |
| Scoring and expert scheduling shared with upstream | [slow4cyl](https://github.com/slow4cyl) and [7catdev](https://github.com/7catdev) on [`d79b282d`](https://github.com/jesdga95/basalt/commit/d79b282da88d4b891a9a76dcb2dc4430de49fa29) and [`5bb7dcc2`](https://github.com/jesdga95/basalt/commit/5bb7dcc21616e212e8b0c3fd1c89dbdcecfbfa51). [slow4cyl](https://github.com/slow4cyl) and [archafton](https://github.com/archafton) on [`4588f4da`](https://github.com/jesdga95/basalt/commit/4588f4da7bf817cacf25775183fdb0058450290f). Document checkpoints by [slow4cyl](https://github.com/slow4cyl) in [`1e2c94fd`](https://github.com/jesdga95/basalt/commit/1e2c94fd58e6eba8bf88d1b9894cf7ff411a4871). |
| Sparse scoring, selection and scan design | [7catdev](https://github.com/7catdev) [#3827](https://github.com/jesdga95/basalt/pull/3827) · [Noir-Lime](https://github.com/Noir-Lime) [#3373](https://github.com/jesdga95/basalt/pull/3373) · [Noir-Lime](https://github.com/Noir-Lime) [#3429](https://github.com/jesdga95/basalt/pull/3429) · [Noir-Lime](https://github.com/Noir-Lime) [#3443](https://github.com/jesdga95/basalt/pull/3443) · [boernerpascal](https://github.com/boernerpascal) [#4095](https://github.com/jesdga95/basalt/pull/4095) · [woodsonl](https://github.com/woodsonl) [#3783](https://github.com/jesdga95/basalt/pull/3783) |

### Verification and memory

| Area | Contributors and original work |
|---|---|
| Verification, radix selection and synchronisation | [M4trixm4n](https://github.com/M4trixm4n) [#3508](https://github.com/jesdga95/basalt/pull/3508) · [boernerpascal](https://github.com/boernerpascal) [#4079](https://github.com/jesdga95/basalt/pull/4079) · [giveen](https://github.com/giveen) [#4126](https://github.com/jesdga95/basalt/pull/4126). [7catdev](https://github.com/7catdev) and [M4trixm4n](https://github.com/M4trixm4n) on [`f29060c2`](https://github.com/jesdga95/basalt/commit/f29060c23361401b55d375403ea67136e68a6bde). Pascal Börner and Claude Code on [`47594035`](https://github.com/jesdga95/basalt/commit/47594035629cc3073cafcf865a4cc1d6b95b1af7). |
| Prompt memory, KV growth, CUDA pinning and cache initialization | [Amekn](https://github.com/Amekn) [#3308](https://github.com/jesdga95/basalt/pull/3308) · [njetty](https://github.com/njetty) [#3748](https://github.com/jesdga95/basalt/pull/3748) · [giveen](https://github.com/giveen) [#3578](https://github.com/jesdga95/basalt/pull/3578) · [MrRoza](https://github.com/MrRoza) [#4271](https://github.com/jesdga95/basalt/pull/4271). [iggerask](https://github.com/iggerask) fixed the empty expert group case in [`21b97319`](https://github.com/jesdga95/basalt/commit/21b97319750696a081b9d7c96646cd06810f826a). |
| Dense allocation and short-read staging | [RBozydar](https://github.com/RBozydar) [#4329](https://github.com/jesdga95/basalt/pull/4329) · [RBozydar](https://github.com/RBozydar) [#4330](https://github.com/jesdga95/basalt/pull/4330) |

### Prompt reads and scheduling

| Area | Contributors and original work |
|---|---|
| Drafting, suffix indexing and system boundaries | [jesdga95](https://github.com/jesdga95) [#3741](https://github.com/jesdga95/basalt/pull/3741) · [hagudelom](https://github.com/hagudelom) [#3745](https://github.com/jesdga95/basalt/pull/3745) · [zohaib-a-ahmed](https://github.com/zohaib-a-ahmed) [#4327](https://github.com/jesdga95/basalt/pull/4327) · [slow4cyl](https://github.com/slow4cyl) [#4314](https://github.com/jesdga95/basalt/pull/4314) and [`94915bb9`](https://github.com/jesdga95/basalt/commit/94915bb9f132ca516f9dc7b94e8486c2080f4748) |
| Prompt text, image chunking and weight streaming | [T910317](https://github.com/T910317) [#3714](https://github.com/jesdga95/basalt/pull/3714) · [GautamtmD](https://github.com/GautamtmD) [#3668](https://github.com/jesdga95/basalt/pull/3668) · [FalconDD](https://github.com/FalconDD) [#3375](https://github.com/jesdga95/basalt/pull/3375). [StevenPereiraCS](https://github.com/StevenPereiraCS) [#3823](https://github.com/jesdga95/basalt/issues/3823) requested on-demand encoder reads. |
| CPU and GPU scheduling references | [M4trixm4n](https://github.com/M4trixm4n) [#3406](https://github.com/jesdga95/basalt/pull/3406) · [Noir-Lime](https://github.com/Noir-Lime) [#3279](https://github.com/jesdga95/basalt/pull/3279) · [bvisible](https://github.com/bvisible) [#3453](https://github.com/jesdga95/basalt/pull/3453) · [robatum](https://github.com/robatum) [#4028](https://github.com/jesdga95/basalt/pull/4028). These proposals informed the fork’s own dispatch choices. |

### Tools and streaming

| Area | Contributors and original work |
|---|---|
| Tool validation, retries and grammar | [shear99](https://github.com/shear99) [#3594](https://github.com/jesdga95/basalt/pull/3594) · [giveen](https://github.com/giveen) [#3369](https://github.com/jesdga95/basalt/pull/3369) · [MarrasFederico](https://github.com/MarrasFederico) [#4132](https://github.com/jesdga95/basalt/pull/4132) · [MarrasFederico](https://github.com/MarrasFederico) [#4334](https://github.com/jesdga95/basalt/pull/4334) · [TheDyXer](https://github.com/TheDyXer) [#4281](https://github.com/jesdga95/basalt/pull/4281). [stondo](https://github.com/stondo) on [`7cf4cdea`](https://github.com/jesdga95/basalt/commit/7cf4cdeaf68eb4796e11df91b49e33ade3c54faa), [hvboq](https://github.com/hvboq) on [`40b513b8`](https://github.com/jesdga95/basalt/commit/40b513b8b9b7c127f9ea6826efb35002a9b392d9). Claude Opus 5.6 is credited on [`8c2def4e`](https://github.com/jesdga95/basalt/commit/8c2def4e7d7bf76d24480be45b33f495a645e305). |
| R4 streaming, UTF-8 markers, retries, scoring and memory | [Noir-Lime](https://github.com/Noir-Lime) [#4470](https://github.com/jesdga95/basalt/pull/4470) · [danielc852](https://github.com/danielc852) [#4571](https://github.com/jesdga95/basalt/pull/4571) · [danielc852](https://github.com/danielc852) [#4576](https://github.com/jesdga95/basalt/pull/4576) · [Noir-Lime](https://github.com/Noir-Lime) [#4561](https://github.com/jesdga95/basalt/pull/4561) · [itsmikeybee](https://github.com/itsmikeybee) [#4581](https://github.com/jesdga95/basalt/pull/4581) · [hvboq](https://github.com/hvboq) [#4290](https://github.com/jesdga95/basalt/pull/4290). [redrumrider](https://github.com/redrumrider) co-authored #4571 and #4576. The #4581 source revision [`8928adfc`](https://github.com/jesdga95/basalt/commit/8928adfcda59a8bca64dae77798b43305196265b) credits Hermes Agent. |

### R5 and R6

| Area | Contributors and original work |
|---|---|
| R5 copy size, cancellation, live prefix reporting and graph fallback | [JacobME-oss](https://github.com/JacobME-oss) [#4590](https://github.com/jesdga95/basalt/pull/4590) · [jayrodge](https://github.com/jayrodge) [#4598](https://github.com/jesdga95/basalt/pull/4598) · [tabipsami](https://github.com/tabipsami) [#4614](https://github.com/jesdga95/basalt/pull/4614) · [anttttti](https://github.com/anttttti) [#4622](https://github.com/jesdga95/basalt/pull/4622). [slow4cyl](https://github.com/slow4cyl) added the fast-read follow-up in [`4b813b785`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/4b813b7854021d10264069b00a462543cc4e0af9). |
| R5 tool parser, fixtures and no-tools behavior | [jamessmhong-droid](https://github.com/jamessmhong-droid) [#4616](https://github.com/jesdga95/basalt/pull/4616) · [redrumrider](https://github.com/redrumrider) [#4522](https://github.com/jesdga95/basalt/issues/4522) · [TheDyXer](https://github.com/TheDyXer) [#4234](https://github.com/jesdga95/basalt/pull/4234). Redrumrider supplied the report, parser change and fixtures. The source commits for #4616 and #4234 also credit Claude Opus 5.6. |
| R6 single-card scan and overlap | [Noir-Lime](https://github.com/Noir-Lime) [#4626](https://github.com/jesdga95/basalt/pull/4626) · [Noir-Lime](https://github.com/Noir-Lime) [#4624](https://github.com/jesdga95/basalt/pull/4624) informed the design. [7catdev](https://github.com/7catdev) contributed the FP32 scan and shared-memory fix in [`ef7e3307`](https://github.com/jesdga95/basalt/commit/ef7e3307a407a29d22cd1e3f653662764305a16e) and [`e34cb6e8`](https://github.com/jesdga95/basalt/commit/e34cb6e80c006657e34489f17eb3e4ef4c19e798). [giveen](https://github.com/giveen) [#4093](https://github.com/jesdga95/basalt/pull/4093) supports in-place state updates. The experimental Tensor Core path stayed out of the release. |

## Forks, kernels and libraries

- [7catdev · BasaltTP](https://github.com/7catdev/BasaltTP) — Earlier single-card work drew on paired TMA projections and stable expert routing. Sampled cutoffs and spare KV capacity informed the design.
- [iostream-dev · Basalt Turbo v0.11](https://github.com/iostream-dev/basalt-turbo-v0.11/commit/27d722d635f941cf09fa55e1a402cdcbd533ec52) — Grammar preflight for eligible copies and the port of the single-byte tokenizer shortcut. Nano keeps its own copy limits.
- [huimengya · basalt-5060ti-turbo](https://github.com/huimengya/basalt-5060ti-turbo/commit/96aa668d6331ce0d61b275930b723e367c7636a4) — Original byte shortcut behind the Turbo port. That source commit lists Codex as author.
- [The ggml authors · llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda) — FP32 activation matrix-vector code adapted in src/models/mistral5/kernels/gdp_window.cuh. The file carries its own MIT notice.
- [Neroued and NInfer contributors](https://github.com/Neroued/ninfer) — Prompt projection work acknowledged in src/prefill/mx8_dense.cu and the bundled notices.

The BasaltTP references are [`6d500ed6`](https://github.com/7catdev/BasaltTP/commit/6d500ed60558bd6aa2f07c6755a5fdefe583edcc), [`74cb9f13`](https://github.com/7catdev/BasaltTP/commit/74cb9f135ad4029e1d60bad80eac12fc3fb8fed3), [`9e469c87`](https://github.com/7catdev/BasaltTP/commit/9e469c878d5b1d2e750702bdedf2cfaa6b221e5c) and [`607bf38e`](https://github.com/7catdev/BasaltTP/commit/607bf38ec7d8245e8583d945c69632477e580993). The [Turbo acknowledgments](https://github.com/iostream-dev/basalt-turbo-v0.11/blob/6cf8317b3d6c3410c28a5758ba8787e66fadfca1/CREDITS.md) trace the byte shortcut back to huimengya’s fork. Keep the [in-file ggml copyright and license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/src/models/mistral5/kernels/gdp_window.cuh) and [NInfer source credit](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/src/prefill/mx8_dense.cu) with the code.

## Models and evaluation

**2026 - Mistral.** See the [original model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) and [Heretic attribution and license](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md#attribution--license). Model weights are obtained separately. The [conversion guide](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/mistral5-nano-5090/weights.md) identifies the pack and the results supplied by its publisher.

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6) — Mistral 5 Nano Preview, tokenizer, Pixtral vision components and multi-token prediction block.
- [synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) — Heretic checkpoint used to make the measured local MXFP4 pack.
- [Philipp Emanuel Weidmann (p-e-w)](https://github.com/p-e-w/heretic) — Original Heretic project credited by the checkpoint publisher.
- [synthetic0x · heretic-mistral5](https://github.com/synthetic0x/heretic-mistral5) — Checkpoint preparation and publisher evaluation code.
- [Mistral · Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) — vLLM fork used in the checkpoint publisher’s evaluation.
- [TIGER-Lab · MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) — Benchmark behind the publisher’s comparison quoted in the Nano weights guide.
- [Jesús Gulfo and Basalt converter contributors](https://github.com/jesdga95/basalt/commit/d2028fcb863f09a668ece90dad193a2fd0f1f2c4) — Converter revision for the measured local pack.
- [jesdga · stock Basalt conversion](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) — Alternative stock model linked in the guide. The local tests used the Heretic conversion.

- [jesdga · Basalt quality reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/0213ca223ffee2d55c5059f597eb51868a8d8585/mistral5-nano-preview) — Reference for Nano score replay. The R9 comparison used 37 selected conversations.
- [Basalt contributors · Nano benchmark fixtures](https://github.com/jesdga95/basalt/tree/14a54d72362ff3c92d15acc19fd3054cf20bc3b6/data/bench/mistral5) — Conversation, prose, structured generation and prompt-read fixtures.
- [slow4cyl · Nano fork](https://github.com/slow4cyl/basalt-zen5-5090-nano) — Local integration, single-card experiments, HTTP fixtures, profile tuning, measurements and release preparation with OpenAI Codex.

The [full Basalt quality suite](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/precision/quality-suite.md#what-it-is) draws prompts from [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) · [ise-uiuc/Magicoder-OSS-Instruct-75K](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) · [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) · [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) · [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) · [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail). This credits the full corpus. The R9 replay used a subset.

## Artwork, typography and tooling

**Pinnacle**, the R9 [desktop cover](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/docs/mistral5-nano-5090/images/r9-desktop.jpg) and [phone cover](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/docs/mistral5-nano-5090/images/r9-mobile.jpg), was generated for this fork with OpenAI image generation via Codex on December 26, 2026. The phone image uses the desktop composition as its reference. Both are included under the repository’s [MIT license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/LICENSE). No external images, logos or typefaces were used in the covers.

**R9 illustrated guide.** The Baba Banga Codex session created the following eight additional illustrations with OpenAI image generation on December 26, 2026. All came from original text prompts without external images, logos or typefaces. Workstation and Memory illustrate concepts. The hardware measurements come from the actual test machine.

- [Workstation](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-workstation.jpg) · [Volumes](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-volumes.jpg) · [Observatory](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-observatory.jpg) · [Two crops from one upload](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/r9.md#reuse-an-image)
- [Weights](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-weights.jpg) · [Context](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-context.jpg) · [Draft](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-draft.jpg) · [Tools](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-tools.jpg) · [Memory](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/images/r9-memory.jpg)

**Benchmark figures.** slow4cyl with OpenAI Codex adapted the earlier plotting code to render [the direct R9 comparison](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/r9-results.md) in desktop and phone layouts. The data comes from [upstream Basalt at `81a9943788`](https://github.com/jesdga95/basalt/commit/81a9943788697c9becc04f7c9dd0d956d32fa8be) and R9, using Basalt’s native fixtures and the fork’s synthetic server workloads. The renderer uses Pillow, FreeType and the Geist fonts.

- [Basalt project](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/assets/basalt-mark.svg) — Project mark and logo artwork in the source tree. The image replay uses the light Basalt lockup.
- [The Geist Project Authors](https://github.com/vercel/geist-font) — Geist and Geist Mono for the web UI and plots. Copyright 2024 The Geist Project Authors. SIL Open Font License 1.1.
- [Pillow contributors](https://python-pillow.org/) — Chart rendering and image processing.
- [FreeType contributors](https://freetype.org/) — Font rendering for charts.
- [OpenAI image generation](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/mistral5-nano-5090/images/christmas.png) — Historical Christmas cover for R3 through R6.
- [OpenAI Codex](https://openai.com/codex/) — Engineering, test and benchmark support, documentation and attribution research for the fork.

The [font license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/serve/web/fonts/OFL.txt) accompanies the typefaces. Credit for the original holiday illustration stays with that edition.

### Development and build tools

[GNU Compiler Collection](https://gcc.gnu.org/) · [CMake](https://cmake.org/) · [Ninja](https://ninja-build.org/) · [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) · [LLVM BOLT](https://github.com/llvm/llvm-project/tree/main/bolt) · [Python](https://www.python.org/) · [Astral · uv](https://github.com/astral-sh/uv) · [Git](https://git-scm.com/) · [GitHub CLI](https://cli.github.com/) · [Docker](https://www.docker.com/)

Desktop and phone preview checks used [Playwright](https://github.com/microsoft/playwright), [Chromium](https://www.chromium.org/), [markdown-it-py](https://github.com/executablebooks/markdown-it-py) and [DejaVu Fonts](https://dejavu-fonts.github.io/).

### Python dependency credits

Thanks to the authors and maintainers of each linked project. Versions come from `uv.lock`. The first group records the packages added to the test environment since the Basalt base. The project links identify the corresponding distributions.

- Added for tests — [attrs 26.1.0](https://pypi.org/project/attrs/26.1.0/) · [jsonschema 4.26.0](https://pypi.org/project/jsonschema/4.26.0/) · [jsonschema-specifications 2025.9.1](https://pypi.org/project/jsonschema-specifications/2025.9.1/) · [referencing 0.37.0](https://pypi.org/project/referencing/0.37.0/) · [rpds-py 2026.9.1](https://pypi.org/project/rpds-py/2026.9.1/) · [typing-extensions 4.16.0](https://pypi.org/project/typing-extensions/4.16.0/)
- Runtime — [Jinja2 3.1.6](https://pypi.org/project/jinja2/3.1.6/) · [MarkupSafe 3.0.3](https://pypi.org/project/markupsafe/3.0.3/) · [numpy 2.5.3](https://pypi.org/project/numpy/2.5.3/) · [pillow 13.0.0](https://pypi.org/project/pillow/13.0.0/) · [psutil 7.2.2](https://pypi.org/project/psutil/7.2.2/) · [pypdf 7.0.1](https://pypi.org/project/pypdf/7.0.1/) · [PyYAML 6.0.3](https://pypi.org/project/pyyaml/6.0.3/) · [regex 2026.9.10](https://pypi.org/project/regex/2026.9.10/) · [tqdm 4.70.1](https://pypi.org/project/tqdm/4.70.1/)
- Other test and transitive packages — [colorama 0.4.6](https://pypi.org/project/colorama/0.4.6/) · [execnet 2.1.2](https://pypi.org/project/execnet/2.1.2/) · [iniconfig 2.3.1](https://pypi.org/project/iniconfig/2.3.1/) · [packaging 26.4](https://pypi.org/project/packaging/26.4/) · [pluggy 1.7.0](https://pypi.org/project/pluggy/1.7.0/) · [Pygments 2.21.0](https://pypi.org/project/pygments/2.21.0/) · [pytest 9.1.1](https://pypi.org/project/pytest/9.1.1/) · [pytest-timeout 2.4.0](https://pypi.org/project/pytest-timeout/2.4.0/) · [pytest-xdist 3.9.0](https://pypi.org/project/pytest-xdist/3.9.0/) · [safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/)

### Notices included in the source tree

Retain the [MIT license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/LICENSE), copyright © 2026 Jesús Gulfo, and the complete [third-party notices](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES). The links below index the notices included with the full Basalt source tree. Some apply only to other models or optional features.

**Libraries and kernels**

[Strata](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L4) · [Project Maya](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L30) · [ggml and llama.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L57) · [llama.cpp gguf-py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L92) · [ExLlamaV3](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L118) · [sushi](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L145) · [stb_image](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L176) · [Infernix](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L204) · [ninfer](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L442) · [ingine-batch](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L542)

#### Model formats and optional features

[ERNIE-5.5-Flash-Preview](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L556) · [Mistral 5 Nano Preview](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L568) · [DeepSeek-V4.1 chat encoding](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L584) · [Qwen4 chat encoding](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L611) · [FFmpeg](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L619) · [marked](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L633)
