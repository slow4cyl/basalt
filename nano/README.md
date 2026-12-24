# MXFP8 verification head measurements

This directory accompanies the proposal to stripe the exact second pass of the existing screened vocabulary head. The first place to look is [the launch audit](audit.txt). [Head timings](head-summary.txt) and [whole-engine timings](bench-summary.txt) include the unfavorable cases. These are independent code-review artifacts. No engine build reads this branch.

| Arm | Basalt source | Tree |
| --- | --- | --- |
| A, base | [b6b0120405b149ea784cc65f8dccaf2672e63499](https://github.com/jesdga95/basalt/commit/b6b0120405b149ea784cc65f8dccaf2672e63499) | `a4b7cef15aaa853526411281cc9bb6fb7347c90a` |
| B, nano | [fae4d4ad27ef4a407fed4530aef7dcb16c8150c7](https://github.com/slow4cyl/basalt/commit/fae4d4ad27ef4a407fed4530aef7dcb16c8150c7) | `4d6a969c07d6f16c852411eebac1fa97a1c05296` |

One RTX 5090 at **600 W** throughout, 170 SMs, Linux x86-64, EPYC 4585PX, driver 620.85.02, CUDA 13.5.79 and GCC 16.2.1. The GPU and builds had an exclusive test window. Both builds used the same machine and toolchain. The executable and object hashes are under [build](build/). All runs use one visible card. No peer transfer or two-card all-max timing is inferred here.

## Recalculate from the records

From this directory, using Python 3 and the standard library, run

```sh
sha256sum -c MANIFEST.sha256
python3 head-report.py | diff -u head-summary.txt -
python3 nano-audit.py | diff -u audit.txt -
python3 bench-report.py engine fixed matched minp control | diff -u bench-summary.txt -
```

The [audit](nano-audit.py) checks commit stamps, placement and trace selection. For each timed engine launch it divides total decode time by total decode windows. The summary compares the arithmetic means of the launch values for A and B. Passes/s is calculated within each launch. When an engine provides no window counter the audit uses ms per generated token and the corresponding row is identified separately. Per-fixture rows average repetitions within a launch. The first prefill follows the generation fixtures. A second prefill has a fresh nonce, and the records check reused tokens. The `pp16384` name describes the target depth. The actual read is 14,856 tokens.

Each eight-launch comparison is A B B A then B A A B, numbered in execution order. The no-speculation control was extended with B A A B after observing a difference in the first four launches. A fresh process loads the model each time. Compare both block directions. The audit also gives a sensitivity check excluding the largest A time. It is descriptive only. No run is dropped from the main comparison. Each window belongs to a longer request, so the many windows do not provide independent repetitions. P99 is nearest rank, pooled by arm. Engine tails are shown by actual width for non-lookup generation, excluding prefill. Total pass times and acceptance include lookup. Width alone does not establish which kernel was dispatched.

## Rebuild

Use the revision listed for each arm. The original comparison used a private build directory and incremental Ninja builds, with separately saved executables and objects, a refreshed commit stamp and a clean Git status for each arm. A clean build per revision also works. From the respective source directory run

```sh
cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  '-DBASALT_MODELS=mistral5;museglimmer;qwen4exp;inkling2' \
  -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DBASALT_BUILD_BENCH=OFF -DBASALT_PYTHON_ENV=OFF \
  -DBASALT_NVTX=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DWERROR=ON
ninja -C "$BUILD" -j20 basalt basalt-bench basalt-device mx_vhead_parity \
  museglimmer_kv_nvfp4_parity museglimmer_attn_parity q8_gemm_test q8_gemm_long_test
ctest --test-dir "$BUILD" -R '^mx_vhead_' --output-on-failure
```

Each [build record](build/) gives the invocation of nvcc for an additional standalone timed compilation, the phases, resource report, Ninja output and binary hashes. Standalone `--time` objects were used to inspect compilation. Timings used the Ninja-built objects. The A harness uses the saved A object ahead of the otherwise matching archive. The link lines and input SHA-256 digests for each arm are included. The baseline mask test separately links the new test source with A's saved object. The CTest addition is on B. The older full parity binary in A has its original cases. The full command for each is `mx_vhead_parity 262144 2 3072` and the mask-only command is `mx_vhead_parity 262144 0 3072 masks`. Single-card shard checks and two distinct scale sets are exercised. The two-card all-max test self-skips.

Two local compiler-sensitive checks report pre-existing findings. `python3 tools/check_spills.py "$BUILD"` reports 209 kernels above the checked-in reference in each build. Against a separately generated A reference the B check passes. `python3 tools/check_pdl_order.py --jobs 10 "$BUILD"` reports 284 unlisted loads in each build. For the baseline inspection, a directory of links to the same CUDA objects replaced the one changed translation unit with its A object. Both pairs of reports are byte-identical, with no finding in this head. No allowlist or repository baseline was changed. [Instruction comparison](build/nano/sass-diff.txt) uses [compare-code.py](compare-code.py) on the two `mx_vhead.cu.o` files. It compares instruction and scheduling words in the single-architecture cuobjdump disassembly. All 33 existing kernels match. There is one new specialization. This comparison applies to this toolchain.

[Memcheck](parity/nano/memcheck.log) and [synccheck](parity/nano/synccheck.log) covered the new kernel in the mask test. [Racecheck](parity/nano/racecheck.log) was a sample, limited to four matching launches after skipping 17. The common argument after the filters in the logs is `mx_vhead_parity 262144 0 3072 masks`. All three checks reported zero errors and racecheck reported zero warnings. These results apply to the instrumented launches on this system.

## Scoring and parity

The local MXFP4 + MTP repack of [synthetic0x's Nano Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) uses [Mistral's Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) as its base. See [model digest](build/model-sha256.txt) and [fixture digests](build/fixtures.sha256). Use a locally available matching pack. The only prompts here are token IDs from public Basalt fixtures. No weights, saved activations or private prompts are distributed. The tests in the code change also run without a pack.

For [head.cpp](head.cpp) and [edge.cpp](edge.cpp), see the link commands under `build/{base,nano}`. Build from the CMake build directory. `$LAB` denotes the test root, `$LAB/src` the source checkout, `$LAB/verify` these harness sources, `$PACK` the pack directory, and `$TMPROOT` an empty temporary directory. `$TOOLCHAIN` denotes the local CMake tool directory. The logs use these path substitutions. For this specific pack only, the head begins at byte 54,944,710,656. Confirm the offset and encoding for your own pack before using the harness. In each microbenchmark process the proxy is packed and widths 1–5 are primed. Do not use the timed path for parity.

```sh
head_bench "$MODEL" 54944710656 synthetic check
head_bench "$MODEL" 54944710656 synthetic timing
head_bench "$MODEL" 54944710656 synthetic stress
edge_bench "$MODEL" 54944710656 synthetic stress
```

`head_bench` and `edge_bench` here mean the two harness executables named `head` and `edge` in the link records. The synthetic inputs use seeded Gaussian queries with native Q8_1 quantization. These deliberately produce much denser masks than the captured queries. Each stress case discards one iteration and measures 21, clearing a separate 256 MiB buffer before the event interval. Stress timings include the rescore alone. No per-mask bandwidth claim is made. In particular, `diagonal` fills one rotated list, while `first1024` sends a contiguous run into one general block. The two schedules have opposite worst cases.

For the replay use a local query file in place of `synthetic` in the check and timing commands. The format at the top of the harness is a sequence of width, sample index and Q8_1 rows. The archived input activations are private. The raw per-call timings, union counts and digests support reanalysis, while exact reproduction of the replay inputs requires the original local capture. The schedule was developed on these captures, so this is not a held-out test. Independent synthetic tests and the public engine fixtures complement it.

The capture has 534 width-2, 520 width-3 and 156 width-4 windows. Each is replayed with depths 0 and 7, the two constants used by the existing screening logic. [Parity CSVs](parity/) report counts and the SHA-256 of each completed FP32 output, plus the number of mismatches with an independently assembled expected result. Each selected score must equal the native dense GPU product bit-for-bit, and each unselected score must retain the first pass's bits. The test also rejects non-finite outputs. The mask CTest adds a double-accumulating CPU check over 512 sampled rows and four columns. `accepted` and `rejected` in the kernel CSVs describe score selection, distinct from draft-token acceptance.

The [kernel data](kernel/) records the CUDA event times before scoring, between scoring and rescoring, and after rescoring. Means are over calls. Logical GB/s for the second pass counts `3168 × union_rows + T × (262144 × 4 + 3456 + 4) + 4 × accepted` bytes per call, divided by aggregate event time. This counts one weight row per union member, all input scores, one query and threshold per column and the selected stores. It is an algorithmic byte count. It excludes cache effects, replicated reads, synchronization and shared memory transactions. The sum of the two stages excludes the rest of decode.

## Independent microbench without a model

[model-free.cpp](model-free.cpp) generates two synthetic matrices using the same random signed E4M3 codes. The first uses one common scale. The second doubles the scale in the first 8,192 rows only, deliberately concentrating the high scores in one band. No model or saved queries are needed. On a little-endian host, compile the generator, then repeat the same A B B A and B A A B timing order separately with each file and each arm's harness.

```sh
c++ -std=c++20 -O3 -Wall -Werror model-free.cpp -o model-free
./model-free equal > equal.dat
./model-free band > band.dat
head_bench equal.dat 0 synthetic check
head_bench equal.dat 0 synthetic timing
head_bench band.dat 0 synthetic check
head_bench band.dat 0 synthetic timing
```

Each generated file is 830,472,192 bytes. The source, matrix digests and results are included, so the distinction between a uniform and a deliberately clustered workload is reproducible. These are untrained matrices. They do not estimate a production speedup.

## Whole engine

Each individual run folder contains a `command` file. The timing sets use the engine as built, with no profiler. Four benchmark series use the repository's own `basalt-bench` and unmodified Mistral fixtures. With speculation, `--expert-cache 5510 --diag-tier-frozen` and the same 72×512 profile pin 190 homes on the GPU and 322 in RAM per layer, with no file or second-card homes. The audit checks startup and final tier counters.

* [engine](engine/) runs chat, structured and prose followed by prefill with adaptive drafting and seed 7. A fixed seed still allows different widths and acceptance.
* [fixed](fixed/) runs chat, prose and prefill twice within each launch with `--reproducible`. This separates the first read from the repeat and puts more weight on short widths.
* [matched](matched/) uses the same fixtures and order as `engine` with `--reproducible`. This setting also changes the engine's rules for wide prompt lookups, so compare A and B within each series.
* [control](control/) uses `--spec 0` for chat, prose and prefill. This omits the MTP layer, so the control requests 5,320 expert slots (28 × 190) to keep the same 190/322 homes per layer. A pilot with the original slot budget reported 196/316 and was rejected before comparison. Compare the control arms only to each other.
* [minp](minp/) runs the public token fixtures through the native line protocol with temperature 0.6, `top_p=1 top_k=0 min_p=0.005`, seeds 87–89 and 768 tokens per request. This reaches the depth-7 case. See [the protocol driver](nano-forced.py). The three generated sequences are checked by SHA-256 over comma-separated token IDs. They are followed by five forced passes, 96 scored rows each, widths 1–5. Every FP32 score row is hashed separately. A forced window may run the screened kernel first. The [serve loop](https://github.com/jesdga95/basalt/blob/b6b0120405b149ea784cc65f8dccaf2672e63499/src/program/serve/decode_loop.hpp#L239) copies logits through [copy_logits](https://github.com/jesdga95/basalt/blob/b6b0120405b149ea784cc65f8dccaf2672e63499/src/models/mistral5/session_decode.cpp#L207-L210), which [regenerates dense scores when needed](https://github.com/jesdga95/basalt/blob/b6b0120405b149ea784cc65f8dccaf2672e63499/src/models/mistral5/session_forward.cpp#L629-L639). This checks returned logits. Use the separate screened replay to test the changed scores directly.
* [greedy](greedy/) uses the repository's greedy identity tool. [proof](proof/) and [profile](profile/) are diagnostic pairs with CUPTI injected, for the adaptive and min-p workloads respectively. Their performance is excluded from the timing comparisons. Each dispatch record lists start, end, stream, graph ID, grid dimensions, block dimensions and mangled name. The trace records only selected kernel names. A nonzero graph ID identifies graph work.

To rebuild the diagnostic library with this toolkit, compile [trace.cpp](trace.cpp) with `c++ -std=c++17 -shared -fPIC -O2 -I/opt/cuda/include trace.cpp -L/opt/cuda/lib -lcupti -o trace.so`. Set `CUDA_INJECTION64_PATH` to the absolute library path and `PROFILE_DIR` to a writable directory for that launch only. `nano-forced.py` uses a test root containing `bin/{base,nano}/basalt`, `logs/{base,nano}/commit`, a checkout at `src`, the injected library in `verify` when profiling, and a `tempdir` file containing a writable temporary path. Set `A` to the model path. The local `checkwindow` guard checks the shared machine's reservation and available resources. For an independent reproduction on a dedicated host use a local executable that checks the GPU is idle, or use the recorded command directly and send the bundled public `requests.txt` lines after READY. Temporary full-logit vectors are removed after hashing.

## Attribution

The underlying Basalt code and test fixtures are from [jesdga95/basalt](https://github.com/jesdga95/basalt) under the [MIT license](../LICENSE), with [third-party notices](../THIRD_PARTY_LICENSES). 7catdev introduced the shared head in [f29060c23](https://github.com/jesdga95/basalt/commit/f29060c23361401b55d375403ea67136e68a6bde). Pascal Börner brought the single-card path to Nano in [#4079](https://github.com/jesdga95/basalt/pull/4079). Giveen's [#4119](https://github.com/jesdga95/basalt/pull/4119) covers completion counters. [#4126](https://github.com/jesdga95/basalt/pull/4126) covers zero-step and radix handling. Both are separate from this scheduling change. The local scheduling work and measurements are by slow4cyl with Codex assistance. No endorsement by earlier contributors is implied.
