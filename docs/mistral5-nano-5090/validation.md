# Verifying the Nano preview

[Build and run](../mistral5-nano-5090.md) · [Engine guide](changes.md) · [Weight recipe](weights.md) · [Earlier service measurements](history.md)

On 24 December 2026 the two builds came from the same [clean engine revision](https://github.com/slow4cyl/basalt/commit/8f57f2b8fd5d4b9ac34e8020dbd0bd8185846412). The release commit adds documentation and test materials. Expect a different commit string on a checkout of the tag. A source archive lacks Git history.

The 64K benchmark, the 1M text sweep, and the comparison with the installed engine answer three different questions. The first compares build choices. The second measures output rates after reading increasing amounts of text. The third checks three short deterministic continuations with placement held fixed. None is a general evaluation of model quality.

## Source and build records

The release [manifest](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/source.json) identifies the upstream base, the tested source tree, compiler configuration, local engine binaries and release commit. [SHA256SUMS](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/SHA256SUMS) covers the release attachments except itself. The GitHub-generated source links are separate archives.

To reproduce the tested tree from the patch, download [nano-engine.patch](https://github.com/slow4cyl/basalt/releases/download/v0.1.2-mistral5-nano-5090/nano-engine.patch) into an empty working directory. These commands leave the changes staged in a new repository. The patch contains the binary expert profile, documentation at the tested revision and build options as well as the engine.

~~~bash
git init nano-code
cd nano-code
git fetch --depth=1 https://github.com/jesdga95/basalt.git a6fe1b60616c838cd158c242befae42fd6df29f6
git checkout --detach FETCH_HEAD
git apply --index --binary ../nano-engine.patch
test "$(git write-tree)" = 191979137ae8f5c0f6b531be706582c588256a5d
~~~

## Native checks

Use two clean extractions, one per build. Run one job that uses the GPU at a time. The release run used `JOBS=16`. From the portable source root after `./build-nano`, or use `build=build-nano-zen5` after `./build-nano --zen5` in the other copy.

~~~bash
build=build-nano-portable
tests=(
  mistral5_prompt_pass_test mistral5_kv_ensure_test mistral5_vision_test loader_test
  engine_session_test batch_rows_test batch_check_test batch_window_test
  between_requests_test slot_meets_test respell_bound_test console_stats_test
  program_header_tests spec_tests mxfp4_cpu_rows_test pool_stress pool_shared_test
  pool_native_test mistral5_kernels_parity mistral5_sdsa_parity router_geometry_test
  mmvq_mx_parity sampler_parity sampler_rows_wide_parity moe_mxfp8_test
  moe_mxfp8_tile_parity expert_tier_test expert_tier_grow_test iq_multi_parity
  expert_cache_zero_order_test
)
cmake --build "$build" --parallel 8 --target "${tests[@]}"
pattern=$(IFS='|'; echo "^(${tests[*]})$")
ctest --test-dir "$build" -j2 -L cpu --no-tests=error -R "$pattern" --output-on-failure
python3 tools/check_isa_isolation.py "$build"
ctest --test-dir "$build" -j1 -L gpu --no-tests=error -R "$pattern" --output-on-failure
~~~

Both builds passed all 18 selected CPU tests and all 12 selected GPU tests. The instruction check found zero functions using AVX-512 outside dispatched kernels. Both binaries ran on the same Zen 5 CPU. This inspection does not replace testing on a second processor.

## Server checks

From the source root, install the locked test dependencies. These tests cover the Nano dialect, tool calls and literal markers, vision request formatting, pass counting, tool choice, retry and ordering.

~~~bash
uv sync --locked --group test
.venv/bin/python -B -m pytest -p no:cacheprovider -q \
  serve/tests/test_mistral5*.py serve/tests/test_tool_choice.py \
  serve/tests/test_pass_counts.py serve/tests/test_tool_markup_retry.py \
  serve/tests/test_quoted_tool_tags.py serve/tests/test_tool_order.py
for config in docs/mistral5-nano-5090/nano-*.json; do
  .venv/bin/python -m serve.config_check "$config" --engine-bin bin/basalt --json
done
~~~

122 tests and 309 subtests passed. Both config files passed validation against the portable engine. Both profiles also completed a local HTTP chat request on the portable engine. The smoke test supplied the actual pack path and used an available loopback port.

## Comparing token IDs

The reference executable was the installed profiled Nano engine identified in [measurements.json](measurements.json). It is machine-specific and is not distributed. The public builds each matched its 768 token IDs across `conv`, `struct` and `prose`. To compare your own reference and candidate binaries, run from a source root with the matching data directory and set `REF`, `NEW` and `PACK` to absolute paths.

~~~bash
export BASALT_NANO_HEAD=1
python3 -B tools/greedy_identity.py "$REF" "$NEW" \
  --model "$PACK" --fixtures "$PWD/data/bench" --tokens 256 -- \
  --gpu 0 --spec 4 --kv fp8 --max-context 65536 --max-running 1 \
  --pool-workers 15 --expert-cache 4292 --diag-tier-frozen \
  --ram-reserve-mib 4096 --vram-reserve-mib 512 \
  --expert-profile "$PWD/data/profiles/mistral5-72x512.prof" --grammar off
~~~

Fixed placement is a diagnostic. The speed runs used automatic placement. Matching greedy token IDs is weaker than matching full probability distributions. See [historical precision checks](history.md#what-the-fidelity-checks-establish) for the separate comparison between two profiled installations.

## Reading the data

- [benchmarks.json](benchmarks.json) contains all four fresh runs in execution order. The reported speed for each workload is the unweighted arithmetic mean of its two rates per build. No run was discarded. Local paths, GPU addresses and machine identifiers were omitted.
- [context.csv](context.csv) contains one native engine session on the Zen 5 build. For each task, [context.py](context.py) keeps the benchmark template and question and inserts repetitions of the middle row of `prefill.ids`. `tok_s` divides generated tokens by the reported decode time. `prompt_ms` is the time for that request with any listed reuse. It is not cold prefill throughput.
- [measurements.json](measurements.json) and [history.md](history.md) refer to earlier profiled builds. The paired service results include their changes to memory reserves, placement and code together.
- [Recreate the figures](figures.md) using the bundled data and fonts. No GPU is needed for chart rendering.
