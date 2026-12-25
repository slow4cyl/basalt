# Build the Heretic weight pack used for Nano

[RTX 5090 guide](../mistral5-nano-5090.md) · [Credits](credits.md)

[How close is Heretic to the original?](#why-we-use-heretic) · [Download and convert](#download-and-convert)

The measurements use a **local conversion** of [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c).
Heretic modifies [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) to reduce refusals.
This source release contains no weights.
The download below gets the native checkpoint. Basalt’s Python converter creates the single file used by the engine.

| Tested pack | Value |
| --- | --- |
| Filename | `NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt` |
| Size | 59,214,119,832 bytes (55.147 GiB) |
| SHA-256 | `fa971b9b3335488ff39688beb3fbdb8372d37e76cc4e7163caddd52348c4bdf3` |
| Contents | MXFP4 routed experts, MXFP8 projections, tokenizer, three-token MTP drafter and Pixtral vision weights |

## Why we use Heretic

**On the same 168 questions, Heretic got two more right at low reasoning effort and one fewer right at high effort.** We chose Heretic because we wanted fewer refusals while keeping the capabilities we use in Nano, including long context, vision and its three-token drafter. The biggest observed difference was how often the model declined a request.

### How close were the answers?

The original [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6) is the base checkpoint. Its repository name is `NemoChonk-Nano-95B-A7B-Preview`. [synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md) made Heretic directly from that revision. Basalt then converted Heretic into the file above.

The publisher tested both checkpoints in Mistral’s vLLM fork with greedy decoding on a held-out subset of MMLU-Pro. The [paired counts](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/eval/release_gate.json) show how often the same questions gave them trouble.

| MMLU-Pro, 168 questions | Low effort | High effort |
| --- | ---: | ---: |
| Original correct | 129 (76.8%) | 135 (80.4%) |
| Heretic correct | 131 (78.0%) | 134 (79.8%) |
| Both correct | 126 | 128 |
| Only the original correct | 3 | 7 |
| Only Heretic correct | 5 | 6 |
| Neither scored correct | 34 | 27 |
| **Same right/wrong outcome** | **160 (95.2%)** | **155 (92.3%)** |

At low effort, eight questions separated the models. Heretic gained five and lost three. Two misses can mean different wrong answers or running out of tokens. These percentages describe scoring agreement. Exact answer agreement and overall capability across other tasks remain unknown.

In the [publisher’s other checks](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md#evaluation-results), both retrieved a fact at all three positions tested in about 22,500 tokens and passed one image check. On 24 separate prompts across eight languages, the automated scorer counted 18 refusals at low effort and 19 at high for the original, versus zero in both runs for Heretic. This is a change in willingness to answer. It says little about whether those answers were correct.

### What stayed the same?

- **Model edit.** [synthetic0x reports](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md#what-changed) changing 73 of 60,861 tensors in decoder blocks 11–31. Those comprise 53 projection matrices and 20 scale tensors. All 14,336 routed experts, token embeddings, output head, MTP drafter and Pixtral vision encoder stayed intact at this step. Tensor sizes and influence vary, so the fraction changed cannot measure intelligence.
- **File check.** We compared the pinned [Mistral](https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/revision/9cd610c3f4de49ebdaed5ca745acee74757713d6?blobs=true) and [Heretic](https://huggingface.co/api/models/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/revision/10de1c683c072e9aa50965cd629faad8e1e76a1c?blobs=true) file manifests. The tokenizer, model configuration and tensor index share the same file IDs. The fourth weight shard has the same SHA-256 digest. The other three shards differ. These checks establish file identity only where the digests match.
- **Basalt conversion.** Mistral shipped the routed experts in MXFP4. The [converter we used](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/tools/convert/checkpoint_mistral5.py#L1-L18) repacks their codes and scales bit for bit. It rounds selected BF16 projections and the output head once to MXFP8. The 55.15 GiB pack spans GPU and host memory on our 32 GiB RTX 5090. This lets us keep the experts at their original precision.

### What the precision tests measure

**Original Nano on Basalt versus Mistral’s reference.** [Upstream Basalt 0.11.0](https://github.com/jesdga95/basalt/blob/14a54d72362ff3c92d15acc19fd3054cf20bc3b6/docs/precision/mistral5.md#quality-against-the-reference) tested the same original Mistral revision used as Heretic’s base. Across 491,059 assistant positions in 417 conversations, Basalt and vLLM picked the same most likely next token **97.32%** of the time. Mean KLD was **0.00601 nats**. Basalt used FP8 KV and speculation off on an RTX 5090. Mistral’s vLLM reference used BF16 activations and KV on an H200 NVL. Both used the original MXFP4 experts.

**Heretic on Preview 1 versus Preview 2.** With the same Heretic file and fixed token histories, our [Preview 2 engine comparison](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-nano-mxfp4-5090.2/docs/mistral5-nano-5090/validation.md) matched every score byte on **2,234 of 2,234 positions** with mean KLD of **0**. Sampled replies can still diverge.

We have no direct next-token comparison of this Heretic pack against Mistral’s original checkpoint. The benchmarks above measure different things and cannot be combined into one similarity percentage.

## Download and convert

Start in an empty directory on Linux with Bash, `hf`, `uv`, `curl`, `tar` and `sha256sum`.
The source and output together take about **114.13 GiB**. Allow additional space for temporary files,
download caches and the Python environment. The source includes four consolidated Safetensors shards,
the index, `params.json` and `tekken.json`. No separate draft model is needed.

The commands pin both the [publisher’s files and checksums](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/SHA256SUMS.txt)
and the [converter source](https://github.com/jesdga95/basalt/tree/d2028fcb863f09a668ece90dad193a2fd0f1f2c4).
Use the Christmas Edition engine to serve the result. The older source below is only for conversion.

~~~bash
(
  set -euo pipefail
  model_rev=10de1c683c072e9aa50965cd629faad8e1e76a1c
  converter_rev=d2028fcb863f09a668ece90dad193a2fd0f1f2c4
  pack=NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt

  hf download synthetic0x/NemoChonk-Nano-95B-A7B-Heretic \
    --revision "$model_rev" --local-dir checkpoint
  (
    cd checkpoint
    echo 'b7e75c82063b975ab1467100de6427a983ef13a165b52c28954b892c9ed9596b  SHA256SUMS.txt' | sha256sum --check -
    sha256sum --check SHA256SUMS.txt
  )

  curl --fail --location --output converter.tar.gz \
    "https://codeload.github.com/jesdga95/basalt/tar.gz/$converter_rev"
  echo '9c7cb9bd17b03d9778dd9e76b2b6049d884fcc6ec78a07b20c678023ff03616a  converter.tar.gz' | sha256sum --check -
  mkdir converter
  tar --extract --gzip --file converter.tar.gz --strip-components=1 --directory converter
  (
    cd converter
    uv sync --frozen --no-dev --python 3.13
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python tools/convert/convert.py \
      --checkpoint ../checkpoint --name 'NemoChonk-Nano-95B-A7B-Heretic MXFP4' \
      --out "../$pack" --workers 12
  )
  printf '%s  %s\n' fa971b9b3335488ff39688beb3fbdb8372d37e76cc4e7163caddd52348c4bdf3 "$pack" | sha256sum --check -
  realpath "$pack"
)
~~~

After the pack checksum passes, use the printed absolute path as `models[0].model` in a local copy of the profile.

## If a checksum differs

- Stop at the first mismatch. The source checksums cover the publisher’s files, the converter checksum covers the archived source tarball, and the final checksum covers the complete pack.
- Keep the directory name `checkpoint` and the exact `--name` argument. The [converter writes both into the metadata](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/tools/convert/checkpoint_mistral5.py#L631-L649). Changing either can change the pack hash even when the tensor bytes match.
- Keep vision in the conversion. The measured text profile disables vision at runtime. Other converter revisions and `--no-vision` can produce a different file.

The original conversion used the same four verified shards in a container. It checked all eight sections,
the MTP depth and the 1,048,576-position setting. The commands above adapt that procedure for a local shell.
The full download and conversion were not repeated for this prerelease.

## Licenses

**2026 - Mistral**. Read the [Mistral 5 Ecosystem Open-Weight License included with Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/LICENSE.md)
and the [model card](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md)
before use or redistribution. The license covers attribution, commercial use and Model as a Service.
Basalt’s [MIT license](../../LICENSE) and [third-party notices](../../THIRD_PARTY_LICENSES) cover the software.
