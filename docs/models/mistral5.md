# Mistral 5 Nano

> [!NOTE]
> For this one-card prerelease, see the [RTX 5090 guide](../mistral5-nano-5090.md) and
> [engine changes](../mistral5-nano-5090/changes.md). The stock pack instructions, image and long-prompt
> examples, two-card results and speed tables below come from upstream Basalt. The prerelease measurements
> use a separate [Heretic conversion](../mistral5-nano-5090/credits.md#model-and-conversion).

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: see the checkpoint's `LICENSE.md` for its commercial
terms): 95B parameters, about 7B active a token, text and images. Runs with the same command as any model:
`basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

The pack is [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

Or build it yourself from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head.
- **Drafter**. The MTP block reads the anchor embedding and the last model state. It has its own attention
  and expert layer and uses the same output weights. It can propose up to three tokens. The target model verifies
  each proposal. On eligible requests the engine can extend the proposed sequence from earlier text.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

**Short reads.** With experts in RAM, the usual threshold for moving from decode windows to a staged
prompt is 320 new rows. With every expert on the card it is 32. A single text request with the drafter's
experts already copied can use windows for up to 400 rows ending within the first 1,024 positions.
That can rise to 768 rows when four priority layers are ready. A resumed suffix can also use ready copies
for up to 832 rows through position 262,144. The exact choice depends on pending transfers, repetition
and the request's reproducibility settings.

**Selective transfers.** One eligible text chunk of up to 10,240 rows ending within the first 16,384
positions can stage only the host experts it needs after a small initial transfer. Certain restored suffixes
also qualify. The GPU groups routes in token order. Its 513 offsets tell the host which of 512 experts have
work. For staged reads of up to 1,024 rows, two separate sets of 24 early transfers can share the rest of the
staging allocation. Copy events protect that shared space until each previous reader has finished.

With 15 active workers, AVX-512 and a compatible SM 12.0 setup, the CPU can take whole groups of one or
two token-expert pairs. The specialized weight layout can raise the group limit to four when worker timing
permits. There is a hard limit of 120 pairs per layer. Sending a 3,072-byte result for each pair can save
a 3,342,336-byte transfer for the expert. Unsupported groups go back to the GPU. Other configurations can
use the usual staged GPU products.

**Large reads.** Chunks hold up to 16,384 rows. Several chunks can share a single transfer of each layer's
experts while keeping separate residual streams and token positions. When memory and the single-slot plan
allow, up to eight chunks of 8,192 rows share a pass. A tail of 80 rows or fewer stays separate. A longer
tail can join a previous piece and run with [prompt precision](../precision/mistral5.md#where-each-stage-rounds).
Prompt and window arithmetic can round differently. Progress and cancellation checks occur between passes.

**Generation.** With `--spec 4`, a normal step checks an anchor and up to three neural proposals.
An eligible single session can use both 16-row work areas to verify up to 32 positions in a step, including
the anchor. Longer proposals come from history or repeating records. A mismatch ends the accepted prefix.
For eligible unseeded sampling the engine can draw from rescored draft alternatives and correct the draw
against the target distribution. Penalties, grammar constraints and other filters limit these optimizations.
See [verification and sampling](../mistral5-nano-5090/changes.md#verification-and-sampling).

## Memory

The main card holds the projections, the head and the active cache. The token embedding stays in RAM.
The loader validates dense tensors and queues reads into one GPU allocation with 256-byte alignment.
The expert tier assigns permanent homes and can cache additional copies on the card. Check the startup log
for the actual placement. A smaller `--expert-cache` can leave space for prompts but may push experts into
the file tier and slow generation.

- **Expert copies.** With one GPU, one slot and automatic placement, spare VRAM can hold pinned experts
  from the drafter and selected target layers. A transfer must complete before the next window can use the
  new mapping. The first target layers in priority order are 1, 2, 4 and 0. Additional room can hold
  frequently missed experts from layers 3 and 5. The CPU and GPU can round an expert sum differently.
- **Prompt staging.** The prompt can reuse completed copies from layers 1 and 2 and, for the short shared
  layout, layer 4. The extra layer saves prompt transfers only. The ordinary pipeline stages two
  layers ahead. A peer can transfer weights directly when supported or through a pinned host buffer.
  Smaller chunks or ordinary decode windows can take over if staging does not fit.
- **Context.** DeltaProduct state has a fixed size. The attention cache grows with token count. With MTP,
  upstream estimates roughly 106 MiB of cells at 16,384 positions, 1.6 GiB at 262,144 and 6.4 GiB at
  1,048,576, in addition to per-slot state. `--kv int8` uses the same space as FP8 here.
- **Reserve.** The engine can drop temporary copies and shrink the space available to future prompts when
  the KV cache grows. `--vram-reserve-mib` sets a separate allowance for CUDA modules, graphs and work
  buffers. A reserve does not guarantee free memory after all runtime allocations.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.
Consecutive user messages are one `[INST]` turn and consecutive assistant messages one reply, their texts a blank line
apart. A user turn of text and then one picture is rendered with the picture first.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Tool calls: one `[TOOL_CALLS]name[ARGS]{json}` per call, several in one reply; the reply's thinking comes back as
  `reasoning_content` and the calls as `tool_calls`, whole or streamed. `tool_choice` `required` or a named function opens the
  call for the model; `none` leaves the tools out of the prompt.
- Structured output: a `json_schema` response format writes the request's schema into `[MODEL_SETTINGS]` beside the effort,
  and `json_object` the schema of any object or array, as the release's tokenizer does. The grammar holds the reply to the
  format as before.
- Stops: `</s>` ends a reply. Sampling options are the server's (`temperature`, `top_p`, `min_p`, `seed`, penalties, `logit_bias`,
  `stop`); greedy is `temperature` 0.

With grammar enabled, Messages accepts `tool_choice.disable_parallel_tool_use` to limit a response to one call.
The parser buffers arguments until it can validate a complete object. A token cap can drop a partial call.
See [tool calls and streaming](../mistral5-nano-5090/changes.md#tool-calls-and-streaming) for retry rules.

## Vision

`--vision dynamic` enables image input on the main GPU. By default the engine pins 3.1 GiB of encoder weights in host RAM
at startup. To read the weights from the model file one layer at a time, use `--vision dynamic --vision-stream` or set
`"vision": "dynamic", "vision-stream": true` in the model entry. Streaming uses about 0.2 GiB of host staging buffers
during encoding. Each new encode reads the weights again, so storage speed affects image latency.

In either mode a picture borrows up to 0.85 GiB of the card from the expert copies while it is encoded and gives it back when
the answer starts. `--vision cpu` and a GPU number (the sidecar) are refused. Without `--vision` a request with an image
gets a 400. A picture is read at its own aspect ratio, up to 1,540 pixels a side, one row of the model's width for each 28 x 28
pixel cell, so a 448 x 336 picture is 192 rows plus 12 line breaks, and a 1,316 x 1,080 one about 1,900.

Checked on a short set of pictures (shapes and colours, printed text, a chart, a CPU graph, a diagram, a 56-pixel square): every
answer names what the picture shows; two pictures in one turn keep their order; a picture in an earlier turn is answered from two
turns later; decode speed after the pictures is within a few percent of what it was before them. `tools/mistral5_vision_gate.py`
runs them against a server; the encoder's rows against a float32 reference of the tower
([precision](../precision/mistral5.md#where-each-stage-rounds)) with `tools/mistral5_vision_parity.py`.

## Long prompts

A passphrase hidden in numbered filler text and asked for at the end came back exactly at about 100K, 250K and 1,035,000
tokens of prompt (at 10%, 50% and 90% of the filler at the first two, 30% at the last), greedy, with `--max-context` set to the
length. `tools/mistral5_long_gate.py` runs it against a server. The DeltaProduct layers carry no cache that grows with the
context, and each sparse attention layer reads its best 2,048 keys, so a long read costs the cells above and a prompt-read
rate that falls with the length.

## Two cards

`--gpu-mode peer` puts the experts' blocks of layers on up to five peer cards beside the main one; the speed tables below
use one peer. A layer split (`--gpu-mode split`) is not available, and a start that asks for it or for a seventh card is refused.
A peer trades activations with the main card over PCIe on every token, so its link sets what it adds: the tables below have
both cards on PCIe 5.0 x8, where the peer adds about 7% to conversation decode, and a [community run](../community.md) with the
peer on PCIe 4.0 x4 (6.8 GB/s) decoded 17% slower than the main card alone.

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left pageable
are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in decode. So with
one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the limit to cover the RAM
tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies: N MiB extra`). On two 16 GB
cards that is about 550 MiB, 174 fewer experts on the peer. An explicit `--peer-reserve-mib` is used as given.

## Flags

- `--max-context N`: default 32,768, 1,024 up to 1,048,576 (the model's training length; there is no scaling to go past it).
- `--spec N` sets the ordinary MTP window. The default of four includes the anchor. Values below two leave the
  drafter unloaded. Eligible history proposals can use a wider verification window.
- `--kv fp8|int8`: the attention cache's rows (default fp8).

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, the default `--max-context`, one request at a time, each row a cold engine (the mean of
two runs). RTX 5090 at 400 W alone, and with an RTX 5060 Ti at 180 W as a peer (`--gpu 0,1 --gpu-mode peer`).
Decode, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Cards | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| 5090 | off (`--spec 0`) | 204 | 203 | 203 |
| 5090 | MTP (`--spec 4`, the default) | 283 | 447 | 268 |
| 5090 + 5060 Ti | off (`--spec 0`) | 215 | 207 | 215 |
| 5090 + 5060 Ti | MTP (`--spec 4`, the default) | 302 | 435 | 302 |

Prompt read, tok/s (the same tool and flags, `-p 16384` and `-p 65536`):

| Cards | 16K tokens | 64K tokens |
| --- | ---: | ---: |
| 5090 | 11,620 | 11,956 |
| 5090 + 5060 Ti | 11,588 | 11,991 |

The second card raises decode; the prompt read is the same within the run-to-run spread, and the drafted conversation rows move
about 5% between two runs.

The 5060 Ti alone (`--gpu 1`, same flags) decodes 65 / 67 / 65 tok/s without the drafter and 80 / 143 / 79 with it, and reads a
16K prompt at 3,899 tok/s.
