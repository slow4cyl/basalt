# Mistral 5 Nano on one RTX 5090 · Basalt 0.11.0

[Preview guide](../mistral5-nano-5090.md) · [Every measurement](upstream-results.json) · [Results CSV](upstream-runs.csv) · [Chart renderer](upstream_chart.py)

Both builds used the same [Nano Heretic MXFP4 pack](weights.md), one RTX 5090 at a **600 W power limit**, one EPYC 4585PX and 48 GiB of RAM. With automatic placement, the preview's generation rates changed by **+39.9% in conversation, +44.2% in prose and +32.9% on structured output** relative to upstream. With placement fixed, the corresponding changes were +4.4%, +1.7% and +2.6%.

<picture>
  <source media="(max-width: 700px)" srcset="images/upstream-phone.png">
  <img src="images/upstream-web.png" alt="Upstream and preview throughput in tokens per second with automatic and fixed expert placement. Exact rates are in the tables below.">
</picture>

## How to read the comparison

- **Automatic** uses each engine’s own expert ranking and memory planner. It measures the combined result of shipping those changes together.
- **Fixed** uses upstream’s ranking on both sides, a 4,147-slot budget across 29 layers including the drafter, and frozen placement. This checks what remains when the engines start with the same experts on the GPU and cannot promote experts as they run. Freezing also changes the available optimizations. Subtracting the two percentages cannot isolate the contribution of one change.
- **Units** are tokens per second. Higher is faster. Chat, prose and structured output measure generation. The last two rows measure input processing. Basalt calls these tests `pp16384` and `pp65536`. With this tokenizer the actual inputs contained 14,856 and 59,331 tokens. No cached tokens counted toward either rate.
- **Scope** is the public portable builds on fixed benchmark fixtures, with a 1,048,576-token limit. The release headline uses a separately profiled HTTP server and different prompts. It has no matched upstream baseline.

Each series ran in upstream, preview, preview, upstream order, starting a new engine for each run. The benchmark kept its default fixture order and warm-up behavior. The tables show the runs in execution order with conversation and prose adjacent for readability. Each mean uses two measurements, with equal weight. Change is `100 × (preview mean / upstream mean − 1)`, calculated before rounding. Two observations per build cannot establish a small effect. The same seed can produce different continuations and lengths across builds.

## Automatic placement

| Test | Upstream 1 | Preview 2 | Preview 3 | Upstream 4 | Upstream mean | Preview mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | 320.59 | 441.66 | 440.85 | 310.09 | 315.34 | 441.26 | +39.9% |
| Prose | 331.98 | 475.85 | 472.09 | 325.42 | 328.70 | 473.97 | +44.2% |
| Structured output | 1,498.97 | 1,984.33 | 1,984.02 | 1,487.25 | 1,493.11 | 1,984.17 | +32.9% |
| Read 14,856 tokens | 21,783.00 | 21,879.20 | 21,911.50 | 22,140.10 | 21,961.55 | 21,895.35 | -0.3% |
| Read 59,331 tokens | 22,706.10 | 23,713.40 | 23,713.40 | 22,714.80 | 22,710.45 | 23,713.40 | +4.4% |

### What changed during generation?

In automatic mode the preview served more expert lookups from GPU memory. Each generation window took less time. The hit percentages pool hits and lookups across each build’s two runs. Window times divide cumulative decode time by the total number of windows. Both the number of tokens accepted per window and the time per window affect throughput.

| Task | Upstream GPU hits | Preview GPU hits | Upstream per window | Preview per window |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 84.0% | 92.4% | 5.254 ms | 4.451 ms |
| Prose | 85.4% | 95.0% | 4.792 ms | 3.857 ms |
| Structured output | 88.6% | 94.1% | 10.164 ms | 8.111 ms |

## Fixed placement

| Test | Upstream 1 | Preview 2 | Preview 3 | Upstream 4 | Upstream mean | Preview mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | 195.15 | 204.99 | 204.56 | 197.22 | 196.19 | 204.77 | +4.4% |
| Prose | 274.46 | 279.43 | 279.16 | 274.97 | 274.71 | 279.30 | +1.7% |
| Structured output | 390.62 | 400.47 | 401.05 | 390.34 | 390.48 | 400.76 | +2.6% |
| Read 14,856 tokens | 21,222.90 | 20,576.20 | 20,604.70 | 20,923.90 | 21,073.40 | 20,590.45 | -2.3% |
| Read 59,331 tokens | 22,767.10 | 23,770.40 | 23,741.90 | 22,767.10 | 22,767.10 | 23,756.15 | +4.3% |

## Expert placement and memory

| Configuration | GPU per layer | RAM per layer | Primary GPU slots | Expert RAM, MiB | KV pool, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream, automatic | 143 | 369 | 4,872 | 34,201 | 6,831 |
| Preview, automatic | 163 | 349 | 5,394 | 32,353 | 6,733 |
| Upstream, fixed | 143 | 369 | 4,147 | 34,201 | 6,831 |
| Preview, fixed | 143 | 369 | 4,147 | 34,201 | 6,733 |

The per-layer columns count the permanent locations of all 512 experts. The primary slot count can also include copies. KV pool size is the engine’s reported budget. It is not a peak memory measurement. No expert spilled to disk on any of the eight timed runs.

We excluded an initial setup pair because upstream put 116 experts on disk while the preview had none there. We waited for host memory to become available, kept the 4,096 MiB RAM and 712 MiB GPU reserves unchanged and restarted the complete series. The results here exclude that pair.

## Repeat the tests

Use separate source trees for [official v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) and the [tested preview engine](https://github.com/slow4cyl/basalt/commit/74085edc1dbf4ee716975ddc4f1174fd64d7688d). The release tag adds documentation and data. The machine used Linux, NVIDIA driver 620.85.02, CUDA 13.5.79, GCC 16.2.1 and SM 120. Both builds used the same Release settings with Zen 5 tuning, GCC PGO and BOLT off. See the [host setup](../mistral5-nano-5090.md) for hardware and clocks.

Start in an empty directory. Set `PACK` to the absolute path of your [converted model](weights.md). Use the same file for both engines. Run one process at a time with no other GPU work.

~~~bash
set -eu
git clone --branch v0.11.0 --depth 1 https://github.com/jesdga95/basalt.git upstream
git clone --branch v0.11.0-nano-mxfp4-5090.1 --depth 2 https://github.com/slow4cyl/basalt.git preview
git -C preview switch --detach 74085edc1dbf4ee716975ddc4f1174fd64d7688d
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
