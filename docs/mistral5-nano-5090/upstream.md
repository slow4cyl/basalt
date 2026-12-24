# Mistral 5 Nano on one RTX 5090 · Basalt 0.11.0 · Preview 2

[Preview guide](../mistral5-nano-5090.md) · [Every measurement](upstream-results.json) · [Results CSV](upstream-runs.csv) · [Chart renderer](upstream_chart.py)

Both builds used the same [Nano Heretic MXFP4 pack](weights.md), one RTX 5090 at a **600 W power limit**, one EPYC 4585PX and 48 GiB of RAM. With automatic placement, the preview's generation rates changed by **+51.6% in conversation, +48.3% in prose and +35.0% on structured output** relative to upstream. With placement fixed, the corresponding changes were +8.4%, +5.6% and +3.3%.

<picture>
  <source media="(max-width: 700px)" srcset="images/upstream-phone.png">
  <img src="images/upstream-web.png" alt="Upstream and preview throughput in tokens per second with automatic and fixed expert placement. Exact rates are in the tables below.">
</picture>

## How to read the comparison

- **Automatic** uses each engine’s own expert ranking and memory planner. It measures the combined result of shipping those changes together.
- **Fixed** uses upstream’s ranking on both sides, a 4,147-slot budget across 29 layers including the drafter, and frozen placement. This checks what remains when the engines start with the same experts on the GPU and cannot promote experts as they run. Freezing also changes the available optimizations. Subtracting the two percentages cannot isolate the contribution of one change.
- **Units** are tokens per second. Higher is faster. Chat, prose and structured output measure generation. The last two rows measure input processing. Basalt calls these tests `pp16384` and `pp65536`. With this tokenizer the actual inputs contained 14,856 and 59,331 tokens. No cached tokens counted toward either rate.
- **Scope** is the public portable builds on fixed benchmark fixtures, with a 1,048,576-token limit. The headline covers 20 requests on a locally profiled HTTP server. There is no corresponding HTTP measurement for upstream.

Each series ran in upstream, preview, preview, upstream order, starting a new engine for each run. The benchmark kept its default fixture order and warm-up behavior. The tables show the runs in execution order with conversation and prose adjacent for readability. Each mean uses two measurements, with equal weight. Change is `100 × (preview mean / upstream mean − 1)`, calculated before rounding. Two observations per build cannot establish a small effect. The same seed can produce different continuations and lengths across builds.

## Automatic placement

| Test | Run 1 upstream | Run 2 preview | Run 3 preview | Run 4 upstream | Upstream mean | Preview mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | 309.16 | 463.30 | 470.57 | 306.83 | 307.99 | 466.94 | +51.6% |
| Prose | 325.92 | 489.72 | 473.46 | 323.59 | 324.75 | 481.59 | +48.3% |
| Structured output | 1,479.16 | 2,036.96 | 2,003.31 | 1,512.98 | 1,496.07 | 2,020.13 | +35.0% |
| Read 14,856 tokens | 22,239.50 | 22,008.90 | 21,911.50 | 22,074.30 | 22,156.90 | 21,960.20 | -0.9% |
| Read 59,331 tokens | 22,960.90 | 23,818.10 | 23,722.90 | 22,732.20 | 22,846.55 | 23,770.50 | +4.0% |

### What changed during generation?

The table separates expert lookups served by the GPU from time per verification window. The hit percentages pool hits and lookups across each build’s two runs. Window times divide cumulative decode time by the total number of windows. Both the number of tokens accepted per window and the time per window affect throughput.

| Task | Upstream GPU hits | Preview GPU hits | Upstream per window | Preview per window |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 84.0% | 92.1% | 5.308 ms | 4.294 ms |
| Prose | 84.7% | 95.0% | 4.798 ms | 3.757 ms |
| Structured output | 88.8% | 94.0% | 9.893 ms | 8.392 ms |

## Fixed placement

| Test | Run 1 upstream | Run 2 preview | Run 3 preview | Run 4 upstream | Upstream mean | Preview mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | 197.05 | 212.90 | 212.70 | 195.53 | 196.29 | 212.80 | +8.4% |
| Prose | 273.90 | 290.12 | 288.34 | 273.85 | 273.88 | 289.23 | +5.6% |
| Structured output | 388.97 | 402.64 | 401.06 | 388.75 | 388.86 | 401.85 | +3.3% |
| Read 14,856 tokens | 21,283.70 | 20,576.20 | 20,576.20 | 21,042.50 | 21,163.10 | 20,576.20 | -2.8% |
| Read 59,331 tokens | 22,793.30 | 23,789.50 | 23,780.00 | 22,749.60 | 22,771.45 | 23,784.75 | +4.4% |

## Expert placement and memory

| Configuration | GPU per layer | RAM per layer | Primary GPU slots | Expert RAM, MiB | KV pool, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream, automatic | 143 | 369 | 4,872 | 34,201 | 6,831 |
| Preview, automatic | 163 | 349 | 5,394 | 32,353 | 6,733 |
| Upstream, fixed | 143 | 369 | 4,147 | 34,201 | 6,831 |
| Preview, fixed | 143 | 369 | 4,147 | 34,201 | 6,733 |

The per-layer columns count the permanent locations of all 512 experts. The primary slot count can also include copies. KV pool size is the engine’s reported budget. Peak memory use appears in the [service checks](validation.md). No expert spilled to disk on any of the eight timed runs.

Both builds used the same reserves of 4,096 MiB in host RAM and 712 MiB in VRAM. Check the placement table when reproducing these tests. Different available memory can change placement and performance.

## Repeat the tests

Use separate source trees for [official v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) and the [tested preview engine](https://github.com/slow4cyl/basalt/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8). The release tag adds documentation and data. The machine used Linux, NVIDIA driver 620.85.02, CUDA 13.5.79, GCC 16.2.1 and SM 120. Both builds used the same Release settings with Zen 5 tuning, GCC PGO and BOLT off. See the [host setup](../mistral5-nano-5090.md) for hardware and clocks.

Start in an empty directory. Set `PACK` to the absolute path of your [converted model](weights.md). Use the same file for both engines. Run one process at a time with no other GPU work.

~~~bash
set -eu
git clone --branch v0.11.0 --depth 1 https://github.com/jesdga95/basalt.git upstream
git clone --branch v0.11.0-nano-mxfp4-5090.2 --depth 2 https://github.com/slow4cyl/basalt.git preview
git -C preview switch --detach 21ad71dc9f66421bc39b750d02fb64e816d226e8
test "$(git -C upstream rev-parse HEAD)" = "14a54d72362ff3c92d15acc19fd3054cf20bc3b6"
test -f "$PACK"
for tree in upstream preview
do
  cmake -S "$tree" -B "$tree/build-portable" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=mistral5 \
    -DCMAKE_CUDA_ARCHITECTURES=120-real -DBASALT_PYTHON_ENV=OFF \
    -DBUILD_TESTING=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DBASALT_HOST_TUNE= -DBASALT_PGO=OFF -DBASALT_BOLT=OFF
  cmake --build "$tree/build-portable" --parallel 16 --target basalt basalt-bench
done
~~~

Run the following in Bash from the same directory. The standard benchmark writes local model and log paths to its JSON. Review those fields before sharing.

~~~bash
set -eu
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
  for tree in upstream preview preview upstream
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

The [results file](upstream-results.json) includes every benchmark JSON record with local filenames and paths normalized, the original file digests, source revisions, executable checksums, profile checksums and placement taken from the engine logs. Decode uses generated tokens divided by engine decode seconds. Prompt throughput uses newly read tokens divided by engine prompt seconds. For wall-clock rates, see each prefill record’s `wall_tok_s`. Use [the chart instructions](figures.md) to regenerate the figures.
