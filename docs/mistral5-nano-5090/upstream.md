# Nano on RTX 5090 · Upstream vs Christmas Edition R3

**Historical R3 measurements.** [See R9 vs upstream Basalt and the 1M sweep](r9-results.md) · [R9 illustrated guide](../mistral5-nano-5090.md)

[Release guide](../mistral5-nano-5090.md) · [Detailed results](upstream-results.json) · [CSV](upstream-runs.csv) · [Plot source](upstream_chart.py)

**R3 reference.** These results predate [the R4 update](r4.md). The comparison builds and numbers are unchanged.

On one **600 W RTX 5090**, the fork achieved **17.4% higher generation throughput in conversation, 17.2% in prose and 17.5% in structured output** than the upstream build with automatic expert placement. With the same experts fixed on both builds, the differences were +9.0%, +6.1% and +3.6%.

<picture>
  <source media="(max-width: 700px)" srcset="images/upstream-phone.png">
  <img src="images/upstream-web.png" alt="Automatic placement. Conversation 388.9 to 456.6 tokens/s. Prose 413.8 to 484.9. Structured output 1,742.9 to 2,048.2." width="100%">
</picture>

## What was compared

Both builds used [the same model pack](weights.md), Zen 5 compiler flags, CUDA 13.5.79, GCC 16.2.1, SM 120 and six LTO workers. PGO and BOLT were off. We used one EPYC 4585PX, 48 GiB of RAM, driver 620.85.02, FP8 KV, a 1,048,576-token limit and 15 CPU workers. See [hardware and clocks](hardware.md) and the separate [profiled server measurements](serving.md).

- [Upstream `d7f166a2bb`](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) was the tip of `main` on December 25, 2026 UTC when we started. Both engines identify as 0.11.0. The older upstream v0.11.0 tag is the source patch base.
- [Fork `104b9ae258`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) is the measured engine. The release commit also includes the guide, build tools, issue template and measurements.
- The [Nano fixture directory](https://github.com/jesdga95/basalt/tree/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2/data/bench/mistral5) has the same Git tree ID, `503efab10da27cb8fb6b53be27ef37d1c7d0f24a`, on both sides. Each build uses its own `basalt-bench`. The order and warm-up follow the benchmark defaults.

All rates are tokens per second. Generation excludes prompt time. The last two rows use engine prompt throughput, with zero prompt tokens reused. The labels `pp16384` and `pp65536` correspond to 14,856 and 59,331 input tokens with this tokenizer. The first three tasks generate very different kinds of text. Repetitive structured output can accept many more draft tokens at once.

## Automatic placement

Each build uses its own expert ranking and memory planner.

| Test | Run 1 upstream | Run 2 fork | Run 3 fork | Run 4 upstream | Upstream mean | Fork mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | 381.67 | 469.98 | 443.18 | 396.14 | 388.91 | 456.58 | +17.4% |
| Prose | 416.32 | 484.18 | 485.69 | 411.24 | 413.78 | 484.94 | +17.2% |
| Structured output | 1,789.79 | 2,044.57 | 2,051.75 | 1,696.05 | 1,742.92 | 2,048.16 | +17.5% |
| Read 14,856 tokens | 21,132.30 | 22,107.10 | 21,976.30 | 21,314.20 | 21,223.25 | 22,041.70 | +3.9% |
| Read 59,331 tokens | 22,987.60 | 23,933.40 | 23,866.00 | 22,697.40 | 22,842.50 | 23,899.70 | +4.6% |

## Fixed placement

Both engines use upstream’s expert ranking and 4,147 slots across 29 layers, including the drafter. Neither promoted or dropped any experts. Freezing the placement also changes which optimizations are available, so subtracting the two gains cannot isolate the cost of ranking.

| Test | Run 1 upstream | Run 2 fork | Run 3 fork | Run 4 upstream | Upstream mean | Fork mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | 197.15 | 214.90 | 214.65 | 196.79 | 196.97 | 214.78 | +9.0% |
| Prose | 275.22 | 291.91 | 291.54 | 274.54 | 274.88 | 291.73 | +6.1% |
| Structured output | 391.44 | 405.73 | 404.88 | 391.02 | 391.23 | 405.30 | +3.6% |
| Read 14,856 tokens | 20,048.60 | 20,547.70 | 20,547.70 | 20,604.70 | 20,326.65 | 20,547.70 | +1.1% |
| Read 59,331 tokens | 22,645.40 | 23,799.00 | 23,751.40 | 22,714.80 | 22,680.10 | 23,775.20 | +4.8% |

Each row has two fresh processes per build in upstream, fork, fork, upstream order. Each mean weights both runs equally. Changes use unrounded means. The two runs per build give limited evidence about small differences. The fixed 14,856-token test even changed direction between pairs. The same seed can produce different continuations and lengths.

## Where the time went

GPU hits pool expert lookups across both runs. Window time divides total decode time by total verification windows. Passes per second are weighted by decode time. Generated token counts show each run separately, in execution order.

### Automatic

| Task | Build | GPU hits | ms/window | Passes/s | Tokens/window | Generated tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Conversation | Upstream | 89.2% | 5.003 | 199.89 | 1.945 | 1,200 / 1,200 |
| Conversation | Fork | 92.3% | 4.250 | 235.32 | 1.939 | 1,200 / 1,200 |
| Prose | Upstream | 91.3% | 4.394 | 227.58 | 1.819 | 1,200 / 1,077 |
| Prose | Fork | 95.1% | 3.745 | 267.05 | 1.816 | 1,200 / 1,137 |
| Structured output | Upstream | 91.4% | 9.604 | 104.12 | 16.697 | 6,597 / 7,562 |
| Structured output | Fork | 93.9% | 8.459 | 118.21 | 17.325 | 7,871 / 7,462 |

### Fixed

| Task | Build | GPU hits | ms/window | Passes/s | Tokens/window | Generated tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Conversation | Upstream | 52.1% | 7.876 | 126.96 | 1.551 | 1,200 / 1,200 |
| Conversation | Fork | 51.9% | 7.430 | 134.59 | 1.596 | 1,200 / 1,200 |
| Prose | Upstream | 66.9% | 5.061 | 197.58 | 1.391 | 1,122 / 1,122 |
| Prose | Fork | 66.3% | 5.014 | 199.43 | 1.463 | 1,122 / 1,122 |
| Structured output | Upstream | 33.1% | 36.830 | 27.15 | 14.409 | 7,500 / 7,500 |
| Structured output | Fork | 33.1% | 38.794 | 25.78 | 15.723 | 7,500 / 7,500 |

## Expert placement and memory

| Build and setting | GPU per layer | RAM per layer | Primary GPU slots | Expert RAM, MiB | KV pool, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream automatic | 143 | 369 | 4,872 | 34,201 | 6,831 |
| Fork automatic | 163 | 349 | 5,394 | 32,353 | 6,733 |
| Upstream fixed | 143 | 369 | 4,147 | 34,201 | 6,831 |
| Fork fixed | 143 | 369 | 4,147 | 34,201 | 6,733 |

Each layer has 512 routed experts. The first two columns count their permanent locations. The engine can also keep temporary copies in GPU slots, so slot counts can exceed the permanent count. Neither engine spilled experts to disk. Both reserved 4,096 MiB of RAM and 712 MiB of VRAM. The KV pool column shows the budget reported by the engine.

## Reproduce the matched comparison

Use Bash on a Zen 5 machine. See the [toolchain requirements](build.md). Set `PACK` to the absolute path of the [converted pack](weights.md) and start in an empty directory with the GPU free. These commands pin the tested code without the additional release documents.

~~~bash
set -eu
git init -q upstream
git -C upstream fetch --depth=1 https://github.com/jesdga95/basalt.git d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2
git -C upstream switch --detach FETCH_HEAD
git init -q fork
git -C fork fetch --depth=1 https://github.com/slow4cyl/basalt-zen5-5090-nano.git 104b9ae2584fc3d3db9509ff756c1358cc4d2b1c
git -C fork switch --detach FETCH_HEAD
test "$(git -C upstream rev-parse HEAD)" = "d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2"
test "$(git -C fork rev-parse HEAD)" = "104b9ae2584fc3d3db9509ff756c1358cc4d2b1c"
test -f "$PACK"
for tree in upstream fork
do
  (
    cd "$tree"
    cmake -S . -B build-nano-zen5 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    -DCMAKE_AR=/usr/bin/gcc-ar \
    -DCMAKE_RANLIB=/usr/bin/gcc-ranlib \
    '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno -fno-reorder-blocks-and-partition' \
    '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno -fno-reorder-blocks-and-partition' \
    '-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG -Xcompiler=-march=znver5,-mtune=znver5' \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=120-real \
    -DBUILD_TESTING=ON \
    -DBASALT_BUILD_BENCH=OFF \
    -DBASALT_MODELS=mistral5 \
    -DBASALT_NVTX=OFF \
    -DBASALT_PYTHON_ENV=OFF \
    -DBASALT_CUDA_RUNPATH=ON
    cmake --build build-nano-zen5 --parallel 14 --target basalt basalt-bench basalt-device
  )
done
~~~

Use the same shell. The benchmark writes local filenames to its JSON. Review them before sharing.

~~~bash
base="$PWD"
results=$(mktemp -d)
for mode in auto fixed
do
  flags=(--expert-cache auto)
  if [[ "$mode" == fixed ]]
  then
    flags=(--expert-cache 4147 --diag-tier-frozen
           --expert-profile "$base/upstream/data/profiles/mistral5-72x512.prof")
  fi
  n=0
  for tree in upstream fork fork upstream
  do
    n=$((n+1))
    log="$results/$mode/$n-$tree"
    mkdir -p "$log"
    (
      cd "$base/$tree"
      bin/basalt-bench --engine bin/basalt --model "$PACK" --gpu 0 --spec 4 \
        --seed 1 -t conv,struct,prose -p 16384,65536 --logs "$log" -o json -- \
        --kv fp8 --max-context 1048576 --max-running 1 --pool-workers 15 \
        --ram-reserve-mib 4096 --vram-reserve-mib 712 --prompt-cache-root 256 \
        --prompt-cache 9 --checkpoint-pool-mib 304 --conversation-cache-mib 2560 \
        --conversation-cache-slots 10 --conversation-cache-min-free-mib 6144 \
        "${flags[@]}" > "$log/result.json"
    )
  done
done
echo "$results"
~~~

[Detailed results](upstream-results.json) preserve both Git IDs, build flags, executable hashes, ranking hashes, all forty task measurements and selected placement logs. Machine-specific paths are replaced by placeholders and local PCI addresses are omitted. The raw digests describe the original files before those edits. In the data files, `preview` denotes this fork.
