# Start Mistral 5 Nano on one RTX 5090

[Release guide](../mistral5-nano-5090.md) · [Build choices](build.md) · [Model conversion](weights.md) · [Test hardware](hardware.md)

Use Linux x86-64 with an RTX 5090, the [build dependencies](build.md#dependencies) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The measured machine had 32 GiB VRAM and 48 GiB RAM. Allow space for a **55.15 GiB** pack, plus the original checkpoint if converting. Close other GPU-heavy programs first.

## 1. Get the source

Download the R9 archive in an empty directory. These commands verify the file against the release checksum.

~~~bash
(
  set -euo pipefail
  release=https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.9
  archive=basalt-zen5-5090-nano-0.11.0.9.tar.gz
  curl -fsSLO "$release/$archive"
  curl -fsSLO "$release/SHA256SUMS"
  grep -F "  $archive" SHA256SUMS | sha256sum --check -
  tar -xzf "$archive"
)
cd basalt-zen5-5090-nano-0.11.0.9
~~~

If you cloned [the release tag](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/v0.11.0-zen5-5090-nano.9) instead, start inside that checkout. Keep the hidden `.github` directory. CMake reads the minimum CUDA version from it.

## 2. Build and get the weights

On a Zen 5 CPU, run the commands below. The default uses Zen 5 instructions. On another supported x86-64 CPU, use `./build-nano --portable` in a fresh extraction. [PGO and BOLT](profiles.md) are optional.

~~~bash
./build-nano
uv sync --locked
bin/basalt --version
~~~

Use a compatible Nano `.basalt` pack. We converted [Nano Heretic](weights.md#download-and-convert) locally. It changes model behavior relative to the [original Mistral release](../models/mistral5.md#pack). The archive contains source and configuration files only. The pack includes the drafter.

## 3. Choose a profile

| Setting | [64K](nano-64k.json) | [1M](nano-1m.json) |
| --- | --- | --- |
| Good starting point for | Chat and shorter prompts | Long documents and tools |
| Total token positions | 65,536 | 1,048,576 |
| KV cache | FP8 | FP8 |
| GPU placement | Automatic | Automatic |
| CPU expert workers | 15 | 15 |
| Speculation level | 4 | 4 |
| Fit requested output to remaining context | On | On |
| Vision | Off | Off |

Both profiles set `"fit-max-tokens": true`. A request for more output than fits is capped at the remaining space. The prompt must still fit. Set the option to `false` in your local file if you prefer an error for an oversized output request. See [vision and streaming examples](r9.md#reuse-an-image).

Keep space for reasoning and the answer inside the limit. If your CPU has fewer cores, remove `pool-workers` from your **local copy** to let Basalt choose. The 1M file reserves 712 MiB of VRAM and 4,096 MiB of RAM. It allows up to ten conversations in a 2,560 MiB RAM cache with a 6,144 MiB free-memory floor. Actual capacity depends on the machine and other applications.

## 4. Start a local server

Set `PACK` to an existing file. This writes a new local configuration with an absolute weight path and keeps the template unchanged. Use `nano-1m.json` instead for the longer profile.

~~~bash
export PACK=/absolute/path/to/NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt
profile=docs/mistral5-nano-5090/nano-64k.json
.venv/bin/python - "$profile" <<'PY'
import json, os, pathlib, sys
p = pathlib.Path(sys.argv[1])
cfg = json.loads(p.read_text())
cfg["models"][0]["model"] = str(pathlib.Path(os.environ["PACK"]).resolve(strict=True))
with open(p.stem + "-local.json", "x") as out:
    json.dump(cfg, out, indent=2)
PY
bin/basalt serve --config "$(basename "$profile" .json)-local.json"
~~~

Each profile gets its own file. On a later launch, run just `bin/basalt serve --config nano-64k-local.json` or `bin/basalt serve --config nano-1m-local.json`. For a completed BOLT build use `bin/basalt-bolt` as the executable. Stop the previous server before switching.

Open [the web UI](http://127.0.0.1:18187) after loading. Both configurations bind to loopback. The API base is `http://127.0.0.1:18187/v1` and the model name is `mistral-5-nano`. Try this in a second terminal.

~~~bash
curl -fsS http://127.0.0.1:18187/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"Describe how basalt forms in two sentences."}],"temperature":0,"max_tokens":256}'
~~~

See [server tests](serving.md) for the difference between first streamed output and the first visible answer. Both configs use FP8 for the KV cache. If you experiment with another cache format and enable persistent disk storage, use a separate directory per format.
