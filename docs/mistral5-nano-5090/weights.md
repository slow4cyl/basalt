# Build the Heretic weight pack used for Nano

[RTX 5090 guide](../mistral5-nano-5090.md) · [Historical measurements](history.md) · [Credits](credits.md)

The measurements use a **local conversion** of [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c).
Heretic modifies [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) to reduce refusals.
Its behavior can differ from the original model. This prerelease contains no weights.
The download below gets the native checkpoint. Basalt’s Python converter creates the single file used by the engine.

| Tested pack | Value |
| --- | --- |
| Filename | `NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt` |
| Size | 59,214,119,832 bytes (55.147 GiB) |
| SHA-256 | `fa971b9b3335488ff39688beb3fbdb8372d37e76cc4e7163caddd52348c4bdf3` |
| Contents | MXFP4 routed experts, MXFP8 projections, tokenizer, three-token MTP drafter and Pixtral vision weights |

## Download and convert

Start in an empty directory on Linux with Bash, `hf`, `uv`, `curl`, `tar` and `sha256sum`.
The source and output together take about **114.13 GiB**. Allow additional space for temporary files,
download caches and the Python environment. The source includes four consolidated Safetensors shards,
the index, `params.json` and `tekken.json`. No separate draft model is needed.

The commands pin both the [publisher’s files and checksums](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/SHA256SUMS.txt)
and the [converter source](https://github.com/jesdga95/basalt/tree/d2028fcb863f09a668ece90dad193a2fd0f1f2c4).
Use the prerelease engine to serve the result. The older source below is only for conversion.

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
