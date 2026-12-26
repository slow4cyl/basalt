# Basalt Nano release history

[Current guide](../mistral5-nano-5090.md) · [All downloads](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases) · [Earlier credits](credits-r6.md)

**December 26, 2026 · [R9](r9.md)** includes the R7 and R8 local builds. [Direct R6 comparison](r9.md#measurements) · [R9 versus upstream](r9-results.md) · [1K to 1M scaling](r9-results.md#context-sweep)

## December 24–25, 2026 · Christmas Edition

**[Christmas update · R6](r6.md)** reads long documents faster. On one RTX 5090 at 600 W, a 65,507-token input went from **2.672 to 2.599 seconds** versus R5, a **2.8%** increase in prompt throughput. On a 262,145-token input, R6 saved 0.27 seconds in one comparison. R5 and R6 returned matching scores on all 320 full-vocabulary checks. [Speed and accuracy](r6.md#results) · [Contributors](credits-r6.md#christmas-update--r6)

**[Christmas update · R5](r5.md)** speeds up copying, checks tool calls, shows cached tokens earlier and keeps old cancellation requests from stopping a new worker. On one RTX 5090, the combined changes raised decode throughput **4.09%** across a mixed test of 38 requests per build. Copying improved most. The 48K document sequence ran slower in that mix. [Results and limits](r5.md#results) · [Contributors and original patches](credits-r6.md#combined-nano-changes-after-r4)

[Christmas R4](r4.md) introduced the streaming, long-read and GPU memory changes. The upstream charts below cover the earlier R3 release.

## R3 against upstream

One RTX 5090 at **600 W**, EPYC 4585PX, FP8 KV and a 1M context limit. The [upstream build](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) and [fork](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) used identical compiler settings without profile training.

<picture>
  <source media="(max-width: 700px)" srcset="images/upstream-phone.png">
  <img src="images/upstream-web.png" alt="Automatic placement. Generation throughput rose 17.4% for conversation, 17.2% for prose and 17.5% for structured output." width="100%">
</picture>

| Workload | Upstream | Christmas Edition | Change | Same placement¹ |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 388.9 | **456.6** | +17.4% | +9.0% |
| Prose | 413.8 | **484.9** | +17.2% | +6.1% |
| Structured output | 1,742.9 | **2,048.2** | +17.5% | +3.6% |
| Read 14,856 tokens | 21,223.2 | **22,041.7** | +3.9% | +1.1% |
| Read 59,331 tokens | 22,842.5 | **23,899.7** | +4.6% | +4.8% |

¹ Rates are tokens/s with automatic expert placement. The final column shows a separate comparison with 4,147 fixed GPU slots and the same expert ranking on both sides. Each mean covers two fresh runs per build, measured in upstream, fork, fork, upstream order. Output lengths varied. [All eight runs, settings and memory use](upstream.md).

In the [separate server comparison](serving.md), the profiled R3 build averaged **543.2 tokens/s** across 20 chat and prose replies, versus **435.3** upstream. This includes reasoning tokens. Returning to a 48K document took 0.68 seconds of prompt time at 1M, down from 2.09. At 64K the same return was slower, 2.88 seconds versus 2.14.

[Results from 1K to 1M inputs](serving.md#generation-rate-by-input-length) · [Validation](validation.md) · [Test hardware](hardware.md) · [Reproduce the tests](reproduce.md)
