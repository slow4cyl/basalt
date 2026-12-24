# Short global attention reads on Muse Glimmer

[Native and isolated timings](audit.txt) · [Engine totals](bench-audit.txt) · [Per-fixture timings](bench-summary.txt) · [Control checks](controls.txt) · [Manifest](MANIFEST.sha256)

This directory contains independent review material for the proposal to pipeline short INT8 prompt reads after a successful prefetch. It includes the controls, commands and raw data behind the submission. The engine does not depend on this directory.

| Arm | Source | Tree |
| --- | --- | --- |
| A, base | [b6b0120405b149ea784cc65f8dccaf2672e63499](https://github.com/jesdga95/basalt/commit/b6b0120405b149ea784cc65f8dccaf2672e63499) | `a4b7cef15aaa853526411281cc9bb6fb7347c90a` |
| B, glimmer | [8a895ced56749ca6c50774c8b620617742a52034](https://github.com/slow4cyl/basalt/commit/8a895ced56749ca6c50774c8b620617742a52034) | `1f9d16a3b3153f94feb2feeed551db99c9a039b3` |

One RTX 5090 with 170 SMs at **600 W**. Linux x86-64, EPYC 4585PX, driver 620.85.02, CUDA 13.5.79, GCC 16.2.1, Release, sm_120a. The runs had the machine's build and GPU reservation. Every timed launch started a new process. Each group was executed in directory number order. The main groups run A B B A then B A A B. No timing is taken from a profiled or instrumented process.

## Recheck the data without a GPU

Run these in this directory with Python 3 and its standard library. Assertions should be enabled.

```sh
sha256sum --quiet -c MANIFEST.sha256
python3 glimmer-audit.py follow trace default negative-trace micro long | diff -u audit.txt -
python3 bench-report.py engine control confirm device focused isolate | diff -u bench-summary.txt -
python3 glimmer-bench-audit.py engine control confirm device focused isolate | diff -u bench-audit.txt -
python3 glimmer-controls.py | diff -u controls.txt -
python3 glimmer-decode.py | diff -u decode.txt -
```

The audits check the recorded commits, placement, GPU cap, requests, exact prefix reuse, token sequences, selected grids, output fingerprints and layout controls. The native audit includes the raw measurements in run order, adjacent pairs, each four-launch block and a sensitivity check excluding the slowest A. All results in the main comparison include every launch. The repeated observations in a process share the same model and history. Use processes as the comparison units. P99 is nearest rank. With fewer than 100 samples in each group it is the observed maximum.

For `basalt-bench` the per-launch decode rate divides total windows by total decode seconds for the generation fixtures. Milliseconds per window is the inverse within each launch. The two columns are averaged separately. The summary gives each fixture, means, changes and the baseline range. Its optional short-width tail tables cover only non-lookup windows of widths 1 through 4. The totals include all generation windows. [The width analysis](decode.txt) separates the initial comparison, the repeat, both together and the separate device comparison. It parses the [engine's W records](https://github.com/jesdga95/basalt/blob/b6b0120405b149ea784cc65f8dccaf2672e63499/src/program/serve/session_request.cpp#L190-L195), including lookup, with the three recorded intervals before verification, during verification and after. Those intervals cover individual windows and have different endpoints from the headline decode clock. Width groups with very few observations are especially sensitive to the first launch of a shape. The two additional single-model groups keep the same benchmark flags and check each placement internally. The two prefill names denote target depths. Check actual prompt lengths and reused tokens in the JSON. The number and acceptance of draft tokens alone do not establish equality of every output token. [Greedy identity](greedy) and the native request records check those separately.

## Build and test

Use a source checkout at the corresponding revision as `SRC` and a separate build directory `BUILD` for each revision. The measurements used incremental Ninja builds with clean source trees, refreshed commit stamps and saved per-revision executables and changed objects. [Build records](build) include the source tree, build output, SHA-256 hashes and the separate timed compiler and resource diagnostics. The additional diagnostics did not supply the objects used in timed trials.

```sh
export CUDA_VISIBLE_DEVICES=0
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  '-DBASALT_MODELS=mistral5;museglimmer;qwen4exp;inkling2' \
  -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DBASALT_BUILD_BENCH=OFF -DBASALT_PYTHON_ENV=OFF \
  -DBASALT_NVTX=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DWERROR=ON
ninja -C "$BUILD" -j20 basalt basalt-bench basalt-device mx_vhead_parity \
  museglimmer_kv_nvfp4_parity museglimmer_attn_parity q8_gemm_test q8_gemm_long_test \
  museglimmer_split_test museglimmer_kv_state_test museglimmer_attn_decode_parity
export BASALT_MUSEGLIMMER_PACK="$MODEL"
ctest --test-dir "$BUILD" -R '^museglimmer_(split_test|kv_state|attn_parity|attn_decode_parity|kv_nvfp4_parity)$' -V
```

The [five focused CTests](parity/glimmer/ctest.log) are on B with the pack set. An [initial CTest run](parity/glimmer/ctest-missing-env.log) omitted the pack environment variable. The KV state executable exited 77, which CTest marked as a failure. All five were rerun with the pack path, including the state test. Only one card was available. The planner covers split layouts without exercising two physical GPUs. The repository tests use their own CPU references. The extra [kernel harness](glimmer.cpp) compares against the inline GPU result and samples an independent CPU calculation with half-rounded inputs. Only the shortest prefix does that CPU check. Zeroes in the CPU fields at larger prefixes mean the reference was skipped.

To rebuild the standalone diagnostic programs use the exact link lines under [build](build) and [parity](parity), or the following equivalent commands on this Linux system with OpenSSL headers and CUDA in `/opt/cuda`. Set `EV` to this evidence directory. Leave `FLAGS` empty for A. Use `FLAGS=-DPROFILE_PREFETCH` for B to mark the prefetched input in the additional field. There is no such build option in the engine. Both programs use the real attention object from the chosen revision ahead of the other archive members.

```sh
cd "$BUILD"
for driver in glimmer glimmer-graph
do
  c++ -O3 -DNDEBUG -std=c++20 -Wall -Werror -DBASALT_CUDA_CC=120 $FLAGS \
    -I"$SRC/include" -isystem /opt/cuda/include "$EV/$driver.cpp" \
    CMakeFiles/museglimmer_kernels.dir/src/models/museglimmer/kernels/attn_prompt.cu.o \
    -o "$driver" -L/opt/cuda/lib libmuseglimmer_kernels.a libmuseglimmer_stq_mxfp8.a \
    -lcudadevrt -lcudart_static -lrt -lpthread -ldl -lcrypto
done
./glimmer 11 4096,32768,66048,262144,503000 1,2,15,16,17,31,32,47,59,65,84,85,86,96,127,128,129,169,170,171,256
./glimmer-graph
```

For each geometry [micro](micro) records an untimed parity comparison and 11 event measurements of a complete call. The digest in each timing row is from the parity comparison. The 256 MiB device write between calls is outside the events. Input codes, varied scale factors, queries and gate inputs are regenerated from a fixed seed. The effective rate counts the causal QK and PV products. The unique-byte rate counts only two packed INT8 arrays, without modeling repeated accesses, intermediate writes, cache hits or physical bus traffic. Expansion into FP16 is timed when used. The earlier DMA is outside the microbench. It is part of the engine work below.

[Graph replay](glimmer-graph.cpp) captures independent requests on two nonblocking streams with different inputs, independent staging, poisoned buffers and guard bytes. Each replay is compared bitwise with the corresponding unstaged reference. This is a kernel-level stress test. Prompt-attention calls in the measured server sequence ran eagerly. [Sanitizer logs](parity/glimmer) contain the exact commands and the kernel filter. The memcheck and synccheck runs request 1, 17, 59, 65, 85, 86, 127, 128, 129, 170 and 171 rows at prefix 4,096. The filter selects only the new kernel, so 171 serves as an uninstrumented fallback. The racecheck subset is 1 and 86. All three runs cover only the selected kernel on this card.

## Native requests

Use the [public NVFP4 conversion](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt/tree/cc9927ff66a17699b784c3840ca2537e61a841d3) of [Meta's model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4). Compare file size and SHA-256 with [the pinned file record](pack-glimmer.txt). [Fixture and source digests](fixtures.sha256) are relative to B's root. Set `MODEL` to the local pack, `LAB` to an empty writable directory, `SRC` to the Basalt checkout, `ENGINE` to the executable of the given arm and `EV` to this evidence directory. Export those variables. The paths in the logs use `$LAB`, `$TMPROOT` and `$TOOLCHAIN` in place of local paths. Use the same card, placement and fixture files for both builds. No model, user prompt, checkpoint or production configuration is included.

The drivers use the public `data/bench/museglimmer/prefill.ids`. [The timed driver](glimmer-tail.py) keeps the same process for the entire growing request history and sends one native line per generation. For each follow-up it adds the previous generated token and just enough public fixture tokens. The request hash is over the whole command, including the trailing LF. The client timer starts just before writing it and ends at the first `T` record. Engine read time comes from `DONE`. Both include work outside the attention kernel. Initial weight loading precedes the first measured request. The final token of an addition is normally reserved for the first decode step. The very beginning of a canonical chunk can also take a separate path. The trace audit resolves actual row counts from those boundaries.

For example, the first A launch of each primary group can be repeated with

```sh
tails=59,65,47,59,65,47,1,17,31,85,86,87,128,129,170,171,172
python3 "$EV/glimmer-tail.py" base follow/1-base 66048 "$tails" host
python3 "$EV/glimmer-tail.py" base default/1-base 66048 "$tails" default
python3 "$EV/glimmer-tail.py" base long/1-base 503000 59,65,47,59,65,47,59,65,47,1,17,31 host
```

Use `glimmer` as the first argument and the corresponding numbered output directory for B. The `default` control is one A B B A block. Each directory contains the exact engine command and settings. The local optional `checkwindow` executable recorded the idle GPU, power and memory immediately before each run. It is only a local machine reservation check. Use `nvidia-smi` to verify the same idle card and power cap on a separate host. None of the speed comparisons uses tracing.

For [trace](trace), [negative-trace](negative-trace) and the separate controls, build the CUPTI library first and use the corresponding output names. The library logs timestamps, stream IDs, graph IDs, grid and block dimensions and selected kernel names. There is no input text or tensor data in the trace. The auto-placement driver enables tracing even without `trace` in the directory name.

```sh
mkdir -p "$LAB/verify"
c++ -std=c++17 -shared -fPIC -O2 -I/opt/cuda/include "$EV/trace.cpp" \
  -L/opt/cuda/lib -lcupti -o "$LAB/verify/trace.so"
python3 "$EV/glimmer-tail.py" base trace/1-base 66048 "$tails" host
python3 "$EV/glimmer-tail.py" base negative-trace/1-base 66048 "$tails" default
short=59,65,47,128,129,170,171,172
for kv in nvfp4 fp8 fp16 int8
do
  SPEC=0 KV="$kv" LAST=64 python3 "$EV/glimmer-tail.py" base formats/"$kv"-base 16541 "$short" host
done
CTX=524288 SLOTS=4 RESERVE=6144 LAST=64 python3 "$EV/glimmer-hybrid.py" base hybrid/1-base 16541 "$short" auto
python3 "$EV/glimmer-reuse.py" base multi
python3 "$EV/glimmer-reuse.py" base abort
```

The [slot tests](multi) use the repository's `batch_identity.run_slots` and compare two requests with their individual baselines, rotating both slot assignments. [Cancellation](abort) uses the native stop operation after the first generated token and during a separate long prefill. The exact number of tokens completed at interruption is timing dependent. The checks compare the completed retries. For the standard benchmark and greedy runs see the [benchmark](engine/1-base/command), [repeat with the same settings](confirm/1-base/command), [control without a drafter](control/1-base/command), [device placement with the drafter](device/1-base/command) and [identity](greedy/command) command files. A [separate two-process trace](profile) repeats the host benchmark with the library above. For that check only, set `CUDA_INJECTION64_PATH` to the library's absolute path and `PROFILE_DIR` to the launch output directory. The trace excludes unrelated kernel names. Its timestamps are diagnostic only. Use private fresh output and cache directories and unset profiling variables before measuring.

## Single-model build check

A small increase in the decode interval recurred with the four-model builds even on a device path where the new schedule cannot run. I repeated the same two spec-16 configurations with just Muse Glimmer enabled. [A](build/alone-base) and [B](build/alone-glimmer) include the exact build commands, source and tree hashes, binary hashes and changed object digests. The build uses a separate directory with `-DBASALT_MODELS=museglimmer -DBUILD_TESTING=OFF` and only the `basalt` and `basalt-bench` targets. The A build was clean, followed by B in that directory. The engine writes its executables in `src/bin` relative to the lab root. I saved them before changing revisions. Compare [host placement](focused) and [device placement](isolate) within their corresponding eight-launch groups. These runs test the sensitivity to build configuration. No speed across different builds or placements is used for a headline.

## Other checks

The standard CUDA 13.5 builds have [identical instruction and scheduling words](build/glimmer/sass-diff.txt) in all 11 existing entry points in this object. [compare-other.py](compare-other.py) reads `cuobjdump --dump-sass` for the two single-architecture objects, normalizing the compiler's anonymous namespace and checking a SHA-256 digest of the words. It ignores source names, addresses outside the encoding, host dispatch and metadata. The new specialization has 182 registers and zero stack with this compiler.

The full local `python3 tools/check_spills.py "$BUILD"` reports 209 kernels exceeding the tracked baseline in A and in B. A local comparison using `--baseline` with a separate reference generated on A passes for B. The local `python3 tools/check_pdl_order.py --jobs 10 "$BUILD"` reports 284 unlisted loads in each case. For the A check, a directory of links to the CUDA objects used the saved A object for the previously changed translation unit. Each report pair is byte-identical, with no entry for this Glimmer kernel. The repository baseline and allowlist are unchanged.

A separate diagnostic compile used NVIDIA's CUDA 13.0.88 toolkit on this host with `-allow-unsupported-compiler` for GCC 16.2.1. That is outside the supported compiler matrix. We linked each resulting device object into a harness with the normal 13.5 host toolchain. This is a secondary compiler check and cannot substitute for the CI platforms. Both objects pass the tracked spill check in isolation. The new specialization has 180 registers and zero stack there. See [compiler flags](build/glimmer/ci-compile.log), [resources](build/glimmer/ci-resource.log) and [the instruction comparison](build/glimmer/ci-sass.txt). With 13.0 the inline INT8 entry changes instruction words, with the same 55,680 instruction bytes. The other ten existing entry points match. All 105 geometry fingerprints match the CUDA 13.5 A results.

For this reason I also measured two separate A B B A / B A A B groups with the 13.0 objects, using the same harness with `11 4096,66048,503000 1,17,47,59,65,85,86,127`. [Inline](offline/inline) leaves `FLAGS` empty for both arms to exercise the pre-existing path. [Prefetch](offline/prefetch) defines `PROFILE_PREFETCH` on B. [The control table](controls.txt) lists both groups. Their inputs are generated afresh with a smaller maximum width than the primary microbench, so compare within this pair of groups. For a single call of each of the 24 shapes, summing the means of process medians gives 146,641.442 → 145,694.080 µs on the inline path (−0.646%) and 146,808.201 → 68,632.880 µs in the prefetch comparison (−53.25%). These sums weight long calls more heavily. The individual inline changes ranged from −1.32% to −0.01%. For example the 503,000 × 59 baseline in the two groups itself differed by 0.47%. I would avoid extrapolating small differences to another compiler or workload.

The local integration experiment uses [garciarsdiego's #4322](https://github.com/jesdga95/basalt/pull/4322) at `c56fe37d542f7c744bc4444e246e6969ebc5b96a`. Its test source is `tests/models/museglimmer/attn_parity.cpp` from that revision. The kernel file for this check starts from B. Change `kSelf = kDirect && kKeys == 32 && !kPipe;` to `kSelf = kDirect && !kPipe;`, both occurrences of `F16, 48, 3>` to `F16, 48, 4>` and both occurrences of `try_launch_staged<F8, 48, 3>` to `try_launch_staged<F8, 48, 4>`. Leave the producer for `kPipe`, raw FP8 and current placement guards in place. See [source digests](parity/glimmer/combined-hashes.txt), the [attention test](parity/glimmer/combined-fp.log) and [quantized KV test](parity/glimmer/combined-kv.log). This is one local resolution of a source overlap. It does not change either proposal. No engine speed or binary in the main comparison includes this combination.

The original #4322 test compiled unmodified with A's headers and attention object also [fails the same three staging sentinel checks](parity/base/combined-base.log). Every line with an output hash matches the combined run. Those FP8 inputs request staging, yet they miss the current threshold of at least 128 new rows and 4,096 total cells. The first has only 2,348 cells, the second has 99 rows and the third only 200 cells. On this device they use inline conversion. See the [prefetch and short-read change](https://github.com/jesdga95/basalt/commit/b54c002e4601bfcb30c894cd8c22ca78a8b405a9) and [host gating](https://github.com/jesdga95/basalt/commit/0e82d9276f93e379426f19d58c04fed424b7ed5f).

For the [adjusted test](parity/glimmer/combined-adjusted.log), change just the three staged FP8 invocations in the #4322 test. In their original order, use `(window, capacity, prefix, rows)` of `(0, 4096 + 300, 4096, 300)`, `(2048, 4128, 4093, 129)` and `(0, 4096, 3896, 200)`. Update the two row labels to `4096..4395` and `3896..4095`. Retain all sentinel, CPU, repeat and bitwise checks, including the ring wrap. The [source digest](parity/glimmer/combined-adjusted.sha256) includes these test-label changes. All three staged planes were written and each result matched the inline path bit for bit. The maximum relative RMS among those cases was 8.59e−5. The full adjusted attention suite and the B quantized KV parity suite passed on that local resolution.

Basalt source and tests are credited to their respective contributors under the repository [license](../LICENSE). The short-read work is from slow4cyl's Glimmer experiments, with Codex assistance on implementation, verification and documentation. The global staging, host placement, hybrid placement and dispatch changes credited in the PR underpin these tests. The evidence includes no converted weights or redistributable model rights.
