<picture>
  <source media="(max-width: 700px)" srcset="docs/mistral5-nano-5090/images/r9-mobile.jpg">
  <img src="docs/mistral5-nano-5090/images/r9-desktop.jpg" width="100%" alt="A single copper column rises among dark basalt pillars.">
</picture>

# Basalt Nano · R9

**Mistral 5 Nano on AMD Zen 5 and one NVIDIA GeForce RTX 5090**

[**Download R9**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.9) · [Quick start](docs/mistral5-nano-5090/setup.md) · [Weights](docs/mistral5-nano-5090/weights.md) · [Measurements](docs/mistral5-nano-5090/r9.md#measurements) · [Credits](docs/mistral5-nano-5090/credits.md) · [History](docs/mistral5-nano-5090/history.md)

Run the web UI or OpenAI-compatible API locally. R9 lets you upload a picture once, ask about a crop later and watch generation speed as the answer streams. When you switch conversations, Nano can resume more of them from cached work.

This independent [Basalt](https://github.com/jesdga95/basalt) fork ships as a **Linux x86-64 source prerelease**. R7 and R8 were local builds. [R9 includes both](docs/mistral5-nano-5090/r9.md).

## Quick start

Check the [CUDA and compiler requirements](docs/mistral5-nano-5090/build.md#dependencies). The test machine had 32 GiB of VRAM and 48 GiB of RAM. The measured [Heretic MXFP4 pack](docs/mistral5-nano-5090/weights.md) takes 55.15 GiB on disk. Obtain the weights separately.

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.9 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
cd basalt-zen5-5090-nano
./build-nano
uv sync --locked
~~~

[Set your model path and start the server](docs/mistral5-nano-5090/setup.md#4-start-a-local-server). Both profiles use FP8 KV, fit the output budget to the remaining context and bind to `127.0.0.1:18187`. Vision starts off.

| Start here | Use it for |
| --- | --- |
| [64K profile](docs/mistral5-nano-5090/nano-64k.json) | Chat, short prompts and everyday coding |
| [1M profile](docs/mistral5-nano-5090/nano-1m.json) | Long documents, tools and repeated questions about the same material |

Already running R6? [Keep your existing pack and upgrade](docs/mistral5-nano-5090/r9.md#upgrade-from-r6). On another supported x86-64 processor, use `./build-nano --portable` in a fresh checkout.

## Try R9

- [Reuse a picture and crop it](docs/mistral5-nano-5090/r9.md#reuse-an-image) within the same image session. The server can reuse image prefixes even when the returned text has different token boundaries.
- [Stream chat timings](docs/mistral5-nano-5090/r9.md#stream-chat-timings) or read totals on the final Responses API object.
- [Inspect the comparison with R6](docs/mistral5-nano-5090/r9.md#measurements). The report covers cold reads, generation, image follow-ups and a return to a parked conversation.

[Setup and results](docs/mistral5-nano-5090.md) · [Implementation notes](docs/mistral5-nano-5090/changes.md) · [Profile training](docs/mistral5-nano-5090/profiles.md) · [Release files and checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.9)

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

## Multi-GPU feedback

I’ve only tested this release with **one RTX 5090**. I haven’t tested multiple GPUs yet. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

<details>
<summary>Model guides and packs from upstream Basalt</summary>

The Nano helper builds Mistral 5 only. This [upstream model table](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md#models) describes the wider source tree. See [the complete model index](docs/models/index.md) for details.

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

</details>

## Credits

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork.

See [full credits and original contributions](docs/mistral5-nano-5090/credits.md), [the attribution ledger](docs/mistral5-nano-5090/r9-attributions.json), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](LICENSE). The [model weights have separate terms](docs/mistral5-nano-5090/weights.md#licenses).
