![Basalt Nano Christmas Edition. An alpine railway winds through a snowy village on a graphics card. Zen 5 and RTX 5090.](docs/mistral5-nano-5090/images/christmas.png)

# Basalt Nano · Christmas Edition

An independent fork of [Basalt](https://github.com/jesdga95/basalt) for **Mistral 5 Nano on AMD Zen 5 and one NVIDIA GeForce RTX 5090**. Run the OpenAI-compatible API or web UI locally with 64K or 1M context. Merry Christmas!

[**Get the release**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.4) · [Setup and results](docs/mistral5-nano-5090.md) · [Changes](docs/mistral5-nano-5090/changes.md) · [Credits](docs/mistral5-nano-5090/credits.md)

**[After R4 · contributors and source commits](docs/mistral5-nano-5090/credits.md#combined-nano-changes-after-r4)** — This branch adapts five Basalt pull requests and two changes from Basalt Turbo. It updates copying, tool calls, cancellation, cache reporting and recovery from a CUDA allocation failure. To build these changes, use `--branch nano/r4-combined` in the quick start below. The command as printed selects the R4 release.

**[Christmas update · R4](docs/mistral5-nano-5090/r4.md)** brings smoother handling of queued text, fixes two cases where tool calls could corrupt or lose a reply, and protects the GPU memory reserve. One step of large document reads took **2.39% less time** on the RTX 5090. The charts below cover the earlier R3 release.

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

## Quick start

This is a **source release** for Linux x86-64. We used 32 GiB of VRAM and 48 GiB of system RAM. The 55.15 GiB [Nano Heretic pack](docs/mistral5-nano-5090/weights.md) is a separate download and conversion. Start with the [build requirements](docs/mistral5-nano-5090/build.md).

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.4 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
cd basalt-zen5-5090-nano
./build-nano
uv sync --locked
~~~

The default build now targets Zen 5 instructions. For another supported x86-64 CPU, use `./build-nano --portable` in a fresh checkout. A [profiled build](docs/mistral5-nano-5090/profiles.md) is optional.

[Start the server](docs/mistral5-nano-5090/setup.md) with the 64K profile for chat. The 1M profile leaves more room for long documents and enables the new checkpoint for eligible raw text.

## What changed

- With automatic placement at 1M, the fork gave 163 experts per layer permanent GPU slots, compared with 143 upstream. The remaining experts live in RAM and can be copied to the GPU temporarily.
- The prompt reader shares work across groups of queries. On eligible long documents, it can save a checkpoint for later questions or edits.
- Short-context INT8 sessions can keep experts resident as the KV cache grows. Both supplied profiles use FP8 KV. [Implementation details](docs/mistral5-nano-5090/changes.md).

## R3 against upstream

One RTX 5090 at **600 W**, EPYC 4585PX, FP8 KV and a 1M context limit. The [upstream build](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) and [fork](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) used identical compiler settings without profile training.

<picture>
  <source media="(max-width: 700px)" srcset="docs/mistral5-nano-5090/images/upstream-phone.png">
  <img src="docs/mistral5-nano-5090/images/upstream-web.png" alt="Automatic placement. Generation throughput rose 17.4% for conversation, 17.2% for prose and 17.5% for structured output." width="100%">
</picture>

| Workload | Upstream | Christmas Edition | Change | Same placement¹ |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 388.9 | **456.6** | +17.4% | +9.0% |
| Prose | 413.8 | **484.9** | +17.2% | +6.1% |
| Structured output | 1,742.9 | **2,048.2** | +17.5% | +3.6% |
| Read 14,856 tokens | 21,223.2 | **22,041.7** | +3.9% | +1.1% |
| Read 59,331 tokens | 22,842.5 | **23,899.7** | +4.6% | +4.8% |

¹ Rates are tokens/s with automatic expert placement. The final column shows a separate comparison with 4,147 fixed GPU slots and the same expert ranking on both sides. Each mean covers two fresh runs per build, measured in upstream, fork, fork, upstream order. Output lengths varied. [All eight runs, settings and memory use](docs/mistral5-nano-5090/upstream.md).

In the [separate server comparison](docs/mistral5-nano-5090/serving.md), the profiled R3 build averaged **543.2 tokens/s** across 20 chat and prose replies, versus **435.3** upstream. This includes reasoning tokens. Returning to a 48K document took 0.68 seconds of prompt time at 1M, down from 2.09. At 64K the same return was slower, 2.88 seconds versus 2.14.

[Results from 1K to 1M inputs](docs/mistral5-nano-5090/serving.md#generation-rate-by-input-length) · [Validation](docs/mistral5-nano-5090/validation.md) · [Test hardware](docs/mistral5-nano-5090/hardware.md) · [Reproduce the tests](docs/mistral5-nano-5090/reproduce.md)

## Multi-GPU feedback

I’ve only tested this release with **one RTX 5090**. I haven’t tested multiple GPUs yet. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

## Credits

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork.

See [contributor and patch credits](docs/mistral5-nano-5090/credits.md), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](LICENSE). The [model weights have separate terms](docs/mistral5-nano-5090/weights.md#licenses).
