<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-mobile.jpg">
  <img src="mistral5-nano-5090/images/r9-desktop.jpg" width="100%" alt="A single copper column rises among dark basalt pillars.">
</picture>

# Basalt Nano · R9

**Mistral 5 Nano on AMD Zen 5 and one NVIDIA GeForce RTX 5090**

[**Download R9**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.9) · [Quick start](mistral5-nano-5090/setup.md) · [Weights](mistral5-nano-5090/weights.md) · [Measurements](mistral5-nano-5090/r9.md#measurements) · [Credits](mistral5-nano-5090/credits.md) · [History](mistral5-nano-5090/history.md)

Run the web UI or OpenAI-compatible API locally. R9 lets you upload a picture once, ask about a crop later and watch generation speed as the answer streams. When you switch conversations, Nano can resume more of them from cached work.

## Get started

[Source archive](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/basalt-zen5-5090-nano-0.11.0.9.tar.gz) · [64K profile](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/nano-64k.json) · [1M profile](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/nano-1m.json) · [Checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9/SHA256SUMS)

1. [Check dependencies](mistral5-nano-5090/build.md#dependencies). Use Linux x86-64. The test machine had 32 GiB of VRAM and 48 GiB of RAM.
2. [Download and verify the archive](mistral5-nano-5090/setup.md) or build from the tag below. This is a source prerelease. Supply the model separately.
3. [Convert the weights](mistral5-nano-5090/weights.md#download-and-convert) or keep a compatible Nano pack. The measured 55.15 GiB MXFP4 pack uses the Heretic checkpoint with a three-token drafter. See [what changes with Heretic](mistral5-nano-5090/weights.md#why-we-use-heretic).
4. [Set the model path and start the server](mistral5-nano-5090/setup.md#4-start-a-local-server). Choose 64K for chat or 1M for long documents. Both templates use FP8 KV and limit requested output to the space left in context.

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.9 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
cd basalt-zen5-5090-nano
./build-nano
uv sync --locked
~~~

## Working with R9

| Task | Guide |
| --- | --- |
| Move from R6 and keep your pack | [Upgrade steps](mistral5-nano-5090/r9.md#upgrade-from-r6) |
| Enable vision and refer back to an uploaded image | [Image sessions and crops](mistral5-nano-5090/r9.md#reuse-an-image) |
| Read timing updates in a streamed answer | [Chat Completions and Responses](mistral5-nano-5090/r9.md#stream-chat-timings) |
| Choose a compiler target or train profiles locally | [Build options](mistral5-nano-5090/build.md) · [PGO and BOLT](mistral5-nano-5090/profiles.md) |
| Inspect the R6 and R9 tests | [Results](mistral5-nano-5090/r9.md#measurements) · [Hardware](mistral5-nano-5090/hardware.md) · [Validation](mistral5-nano-5090/validation.md) |
| Trace a change to its source | [Changes](mistral5-nano-5090/changes.md) · [Attribution ledger](mistral5-nano-5090/r9-attributions.json) |

Testing covers a single RTX 5090. [Share a multi-GPU result](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md) with the GPU models, CPU, RAM, context length and split settings. Remove private prompts and paths from logs.

[License](../LICENSE) · [Third-party notices](../THIRD_PARTY_LICENSES) · [Model terms](mistral5-nano-5090/weights.md#licenses) · [Full credits](mistral5-nano-5090/credits.md)
