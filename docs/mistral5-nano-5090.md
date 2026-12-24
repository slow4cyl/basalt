# Mistral 5 Nano on RTX 5090

This is a source preview for running one request at a time with MXFP4 experts split between GPU and system memory.
It includes adaptive speculation, lookup verification up to 32 positions, prompt reuse, sparse attention kernels
and CPU expert scheduling. The usual four positions include the anchor. The engine checks each draft.

The [updated engine](https://github.com/slow4cyl/basalt/commit/1dbff089001eaae5c4e8839ccb7d1688f729ab6f)
keeps the [original Basalt base](https://github.com/jesdga95/basalt/commit/a6fe1b60616c838cd158c242befae42fd6df29f6),
the preview's AVX-512 dispatch checks and the optional build settings from
[PR 3861](https://github.com/jesdga95/basalt/pull/3861).
[PR 3678](https://github.com/jesdga95/basalt/pull/3678) tracks a separate port onto newer upstream code.

## Changes in v0.1.1

- Short text requests can process the final token with the prompt. Decode checks that the saved row still
  matches the token and position before using it. Sampling stays in decode.
- A first message of 2,048–4,095 tokens can keep a checkpoint at token 1,024 for later edits.
  This needs at least six prompt cache entries and enough free space. The server checks the full prefix before reuse.
- During prompt processing, the GPU scores each attention panel in two groups. The CPU reuses vector loads
  across four output rows and adjusts its share of small expert groups as it measures worker time.
- For one to four verification rows in the 32K, 64K and 128K attention buckets, the GPU collects the best
  keys using a shared cutoff. The existing selector handles other sizes and the fallback cases.

## Build and try it

Start in the extracted source directory, including its hidden `.github` folder. On Linux x86-64 use a CPU with
AVX2, FMA and F16C, CUDA 13 with a compatible driver and GCC host compiler (13 or newer),
CMake 3.24 or newer, Ninja and Python 3.
The following builds the engine and benchmark for Blackwell SM 120. It leaves host instruction selection at
the project defaults. Supply your own Mistral 5 Nano MXFP4 `.basalt` pack with MTP.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=mistral5 -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON
cmake --build build -j4 --target basalt basalt-bench
```

```bash
PACK=/path/to/model.basalt
BASALT_NANO_HEAD=1 bin/basalt-bench --engine bin/basalt --model "$PACK" \
  --gpu 0 --spec 4 --seed 1 -t conv,struct,prose --logs ./nano-logs -o json -- \
  --kv fp8 --max-context 65536 --max-running 1 --expert-cache auto
```

Keep the same pack, KV type, context and seed across comparisons. This is a short, seeded check with the
standard fixtures. The live conversational measurements used different requests and allowed unseeded sampling.
Record the expert placement in `nano-logs/engine.log` and the tokens/s, passes/s and acceptance for each fixture.
If GPU memory is tight, start with a smaller context.

For the API server, enable `-DBASALT_PYTHON_ENV=ON` and build the default target with `cmake --build build -j4`
to prepare the Python environment and helpers. See [building](building.md) and [running](running.md).
To exercise the prompt changes, send a short text request, then open and edit a document in the same running
server. The local checks used one slot with `--prompt-cache 9 --prompt-cache-root 256 --checkpoint-pool-mib 304`.
The benchmark above runs fresh requests and does not measure reuse between edits.

## Optional Zen 5 build

Use a **separate checkout** because builds write to the source tree's `bin/` directory. This example needs
a Zen 5 CPU and a GCC version that accepts `znver5`. Run the resulting binaries only on a compatible machine.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=mistral5 -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON \
  -DBASALT_HOST_TUNE=znver5 -DCMAKE_CXX_FLAGS="-march=znver5 -mprefer-vector-width=512"
cmake --build build -j4 --target basalt basalt-bench
```

`BASALT_HOST_TUNE` changes scheduling. The explicit `-march` enables host-specific instructions across C++
and can cause an illegal instruction on other CPUs. GCC PGO and LLVM BOLT are optional, off by default, and
require [local training](building.md). No compiler profiles or model weights are included.

## Limits and settings

- Start with one GPU. A second card can hold experts with `--gpu 0,1 --gpu-mode peer`. Peer mode bypasses
  several optimizations and has not been tested here. This snapshot has no two-card tensor parallelism.
- `BASALT_NANO_HEAD=1` asks the engine to filter output candidates on compatible packs. Check for
  `output head: in-place filter with native verification` or a fallback in the startup log.
- The specialized MXFP4 sector layout needs a build targeting AVX-512 VNNI and BW, an eligible pack,
  automatic placement and 15 pool workers. The default portable build uses the standard CPU layout.
  The custom CPU grouping only applies to a matching two-group, 16-core topology. On other systems start
  with the default worker count. Use `--pool-workers 15` only when comparing that configuration.
- Leave the experimental `BASALT_NANO_EXPERTS` arithmetic path and grouped image switches unset.
  Automatic placement and the draft schedule can change continuations even with a fixed seed.
- The console can truncate draft statistics after position 16. See [the separate reporting fix](https://github.com/jesdga95/basalt/pull/3971).
  Historical performance and precision tables in the general Basalt guides describe upstream runs.

## Credits

Thanks to [Pascal Börner](https://github.com/jesdga95/basalt/pull/4095) for the cutoff selection algorithm
adapted here for narrow verification windows.

Based on [Basalt](https://github.com/jesdga95/basalt) by jesdga95 and contributors. Thanks to
[7catdev](https://github.com/jesdga95/basalt/pull/3827) for the kernel work, including paired projections
and expert routing, and to [BasaltTP](https://github.com/7catdev/BasaltTP/commit/9e469c878d5b1d2e750702bdedf2cfaa6b221e5c)
for the sampled cutoff and [spare KV workspace idea](https://github.com/7catdev/BasaltTP/commit/607bf38ec7d8245e8583d945c69632477e580993).
Other influences include [Noir-Lime's sparse attention](https://github.com/jesdga95/basalt/pull/3429),
[M4trixm4n's sparse expert work](https://github.com/jesdga95/basalt/pull/3406) and
[GautamtmD's mixed image support](https://github.com/jesdga95/basalt/pull/3668).
The snapshot commit credits additional ports. See [LICENSE](../LICENSE) and [third-party notices](../THIRD_PARTY_LICENSES).
