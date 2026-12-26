# Rebuild the profiled Nano engine

[Build choices](build.md) · [Training inputs and reference digests](profile-inputs.json) · [Native measurements](upstream-results.json)

Use `./build-nano` for the standard native build. The comparison against upstream main used that compiler recipe. The R3 service and the [R4](r4.md), [R5](r5.md), [R6](r6.md) and [R9](r9.md) engines used GCC profile-guided optimization (PGO) followed by LLVM BOLT. The difference between those binaries was never isolated in the upstream comparison.

PGO teaches GCC which C and C++ paths are common. BOLT then uses a second set of execution counts to rearrange the linked x86-64 machine code. Both training passes run inference on synthetic text. They leave the model weights unchanged.

## Before starting

Use a **fresh extraction for each build** on a Zen 5 system. Follow the [dependencies](build.md#dependencies) and [pack instructions](weights.md). Training targets the tested Nano MXFP4 pack with its MTP drafter, 15 CPU workers and one 32 GiB RTX 5090. The reference host had 48 GiB RAM. Leave the GPU and enough host RAM available for the whole build. There is no automatic reduction in the 1M context target.

- Install GNU binutils and the `gcov-dump` corresponding to your GCC. Set `GCOV_DUMP` if it is versioned.
- For the full build, put `llvm-bolt` and `merge-fdata` from the same LLVM installation on `PATH`. Supply its `libbolt_rt_instr.a`. Some distributions package these separately. The reference used Arch Linux's `llvm-bolt` package 23.1.7-3.
- Keep the source path simple, without spaces or shell punctuation. Use an absolute model path. Run on a trusted local machine. The compiler and engine logs under `build-nano-profile/` may contain local paths.
- The helper uses the first CUDA-visible GPU, honors `CUDA_VISIBLE_DEVICES` and never stops another process to make room. It uses the engine's stdin protocol. It does not start the HTTP server or change GPU settings.

### Inspect without training

```bash
export PACK=/absolute/path/to/NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt
export BOLT_RT=/absolute/path/to/libbolt_rt_instr.a
JOBS=12 ./build-nano --plan --profile "$PACK" --bolt-runtime "$BOLT_RT"
```

This prints the build steps without compiling, profiling, or opening the pack. The [profile driver](../../tools/nano-5090/profile_build.py) keeps training and compilation in one build directory. Choose **one** of the following commands.

### Full PGO and BOLT

```bash
JOBS=12 ./build-nano --profile "$PACK" --bolt-runtime "$BOLT_RT"
```

The program at `bin/basalt` uses GCC PGO. The separate `bin/basalt-bolt` adds the final BOLT layout. The two binaries share `bin/` and the same checkout data. The BOLT pass applies only to the engine. After `uv sync --locked` and creating the [local 1M configuration](setup.md#4-start-a-local-server), start the optimized server with the following command.

```bash
bin/basalt-bolt serve --config nano-1m-local.json
```

### PGO only

```bash
JOBS=12 ./build-nano --profile "$PACK" --pgo-only
```

This stops after GCC profile use. It needs no LLVM BOLT tools. Select `bin/basalt` for serving.

## What the recipe does

1. **Instrument the host code.** Keep the [native flags](build.md#reproduce-the-native-comparison) and add [GCC counters](https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html) with atomic updates. The [CMake hook](../../tools/nano-5090/profile.cmake) excludes the integer mixed-dot file `prompt_mixed_avx512.cpp` from profiling and LTO in both passes. Its inner loops would otherwise update counters on every block. The vision sidecar's host pass gets `-fno-math-errno`.
2. **Train GCC.** Feed the [synthetic workload](../../tools/nano-5090/train.py) to two successive engine processes. Check each request's finish state, prompt length, cache format, expert placement and lack of spill. Check the worker pool, prompt, session, tier and serving counters with `gcov-dump`. The reference produced 173 counter files and exercised functions in all 17 audited C++ units.
3. **Compile with the counts.** Use `-fprofile-use`, [partial training](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html#index-fprofile-partial-training), `-Werror=coverage-mismatch` and `-fno-reorder-blocks-and-partition`. The linker retains relocations with `--emit-relocs --no-relax`. The helper checks that the counters and CUDA fat binary stayed unchanged through the rebuild.
4. **Train BOLT.** Instrument the PGO engine using [LLVM BOLT](https://github.com/llvm/llvm-project/blob/main/bolt/README.md). Skip instrumentation of the mixed-dot function identified by `nm`. Record each training process separately and merge their files with `merge-fdata`. The original merge produced 38,283 records.
5. **Optimize the original PGO engine.** Use `--reorder-blocks=ext-tsp --reorder-functions=cdsort --split-functions --split-all-cold`. Check the BOLT note and the CUDA image before exposing the optimized copy. A successful run writes `build-nano-profile/profiles.json` with the command arrays, profile digests, training counts and executable hashes.

## Training inputs and limitations

Each compiler pass uses 17 requests with fixed seeds and no benchmark continuations. The FP8 pass includes an extra long synthetic document. The shorter INT8 run exercises a different prompt path. It does not change the service's FP8 choice.

| KV cache | Limit | Requests | Longest observed input | GPU expert slots | RAM experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 1,048,576 | 9 | 621,636 tokens | 5,394 | 32,353 MiB |
| INT8 | 61,440 | 8 | 54,709 tokens | 7,395 | 25,512 MiB |

The [input record](profile-inputs.json) contains the request digests, limits, reference placement, generated counts, tool hashes and 33 source paths without GCC counters. The R3 logs reported five relocations that BOLT could not analyze, and nine functions with a profile that it could not optimize. A successful build does not imply every function was optimized.

The public procedure reproduces the compiler stages and request bytes. It generates fresh counters in the checkout, uses the local CUDA library path and omits the reference machine's object cache, private runtime path and compiler path rewriting. The original build supplied the measured executable. Local tool versions, paths, placement and generated lengths can change binary hashes and performance. No counter files or model weights are included.

## Rebuilding the recipe

We ran the public helper end to end on a clean export of R3 with the compiler and tool versions above. The 34 training requests matched the archived input digests. GCC produced 173 counter files. BOLT merged 38,273 profile records. All four training sessions reported zero expert spill, and the CUDA image hash stayed the same across the instrumented, PGO and final optimized engines. Both final executables returned a version successfully.

GCC reported the same 33 missing counter files as the reference. BOLT again reported five relocations it could not analyze and nine profiled functions it could not optimize. It skipped some functions with cold fragments. These diagnostics did not prevent the build. See `build_helper_check` in [profile-inputs.json](profile-inputs.json) for this reproduction's hashes and counts. The [server benchmark](serving.md) used the original profiled executable.
