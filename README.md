![Basalt Nano Christmas Edition. An alpine railway winds through a snowy village on a graphics card. Zen 5 and RTX 5090.](docs/mistral5-nano-5090/images/christmas.png)

# Basalt Nano · Christmas Edition

An independent fork of [Basalt](https://github.com/jesdga95/basalt) for **Mistral 5 Nano on AMD Zen 5 and one NVIDIA GeForce RTX 5090**. Run the OpenAI-compatible API or web UI locally with 64K or 1M context. Merry Christmas!

[**Get R6**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.6) · [Setup and results](docs/mistral5-nano-5090.md) · [Changes](docs/mistral5-nano-5090/changes.md) · [Credits](docs/mistral5-nano-5090/credits.md)

**[Christmas update · R6](docs/mistral5-nano-5090/r6.md)** reads long documents faster. On one RTX 5090 at 600 W, a 65,507-token input went from **2.672 to 2.599 seconds** versus R5, a **2.8%** increase in prompt throughput. On a 262,145-token input, R6 saved 0.27 seconds in one comparison. R5 and R6 returned matching scores on all 320 full-vocabulary checks. [Speed and accuracy](docs/mistral5-nano-5090/r6.md#results) · [Contributors](docs/mistral5-nano-5090/credits.md#christmas-update--r6)

**[Christmas update · R5](docs/mistral5-nano-5090/r5.md)** speeds up copying, checks tool calls, shows cached tokens earlier and keeps old cancellation requests from stopping a new worker. On one RTX 5090, the combined changes raised decode throughput **4.09%** across a mixed test of 38 requests per build. Copying improved most. The 48K document sequence ran slower in that mix. [Results and limits](docs/mistral5-nano-5090/r5.md#results) · [Contributors and original patches](docs/mistral5-nano-5090/credits.md#combined-nano-changes-after-r4)

[Christmas R4](docs/mistral5-nano-5090/r4.md) introduced the streaming, long-read and GPU memory changes. The upstream charts below cover the earlier R3 release.

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

## Quick start

This is a **source release** for Linux x86-64. We used 32 GiB of VRAM and 48 GiB of system RAM. The 55.15 GiB [Nano Heretic pack](docs/mistral5-nano-5090/weights.md) is a separate download and conversion. Start with the [build requirements](docs/mistral5-nano-5090/build.md).

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.6 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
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
