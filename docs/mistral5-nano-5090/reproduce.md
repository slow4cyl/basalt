# Reproduce the R3 64K build comparison

[Throughput data](benchmarks.json) · [Candidate checks](candidate-checks.json) · [Upstream comparison](upstream.md) · [Weights](weights.md)

See [R9 versus upstream Basalt](r9-results.md#native-runs) and [R6 to R9 reproduction](r9.md#reproduction).

**R3 reference.** These results predate [the R4 update](r4.md). The comparison builds and numbers are unchanged.

This test compares two build recipes for the same source on one AMD EPYC 4585PX and one RTX 5090 at a 600 W limit. Both use Mistral 5 Nano Heretic MXFP4, FP8 KV, a 65,536-token limit, speculative depth 4 and 15 CPU workers. The native build targets Zen 5 and adds GCC link-time optimization. That combination makes this a comparison of complete builds. It cannot assign a change to one specific instruction or compiler flag. Both omit training profiles and BOLT.

## Prepare two clean builds

Start in a full Git checkout of the R3 release (`v0.11.0-zen5-5090-nano.3`) with the [build prerequisites](build.md). Point `PACK` to an absolute path. Run these commands in one Bash session. They use two detached worktrees so both binaries carry the tested engine commit. The public checkout supplies the build helper.

```bash
set -euo pipefail
export PACK=/absolute/path/to/model.basalt
KIT=$(pwd)
RUN=$(mktemp -d)
REV=104b9ae2584fc3d3db9509ff756c1358cc4d2b1c
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1
for mode in portable zen5
do
  git worktree add --detach "$RUN/$mode" "$REV"
  install -Dm644 "$KIT/tools/nano-5090/build.py" "$RUN/$mode/tools/nano-5090/build.py"
  (
    cd "$RUN/$mode"
    python3 -IB tools/nano-5090/build.py "--$mode" --jobs 14
    bin/basalt --version
  )
done
```

The helper is an untracked file in each worktree. It only configures and builds the engine and its companion tools. A build from the release archive can have a different version stamp. To reproduce the exact source revision, use the worktrees above.

## Generate the three benchmark workloads

Keep all other users of the GPU idle. Check the card, its power limit and free memory before starting. The automatic expert cache depends on available memory. Each invocation starts a fresh engine with the same built-in warm-up, prompt files and seed.

```bash
nvidia-smi --query-gpu=name,power.limit,memory.free --format=csv
for id in 1-portable 2-zen5 3-zen5 4-portable
do
  mode=${id#*-}
  mkdir "$RUN/$id"
  (
    cd "$RUN/$mode"
    bin/basalt-bench --engine bin/basalt --model "$PACK" \
      --gpu 0 --spec 4 --seed 1 -t conv,struct,prose \
      --logs "$RUN/$id" -o json -- \
      --kv fp8 --max-context 65536 --max-running 1 \
      --expert-cache auto --pool-workers 15
  ) > "$RUN/$id/result.json"
done
```

The tables in the data file use the arithmetic mean of each build’s two `tok_s` values for that task. Positive change means faster generation with the native build. Inspect token counts, accepted drafts, time per window and expert placement alongside the rates. The same seed can produce different continuations. These are engine decode rates on benchmark prompts. They exclude prompt processing, network time and loading.

## Run the focused checks

The CPU and GPU test names are also recorded in [candidate-checks.json](candidate-checks.json). The 3,072-wide output-head case uses the `mx_vhead_parity` executable. The ISA check applies to the portable build. The native binary requires a Zen 5 CPU.

```bash
targets=(
  mistral5_prompt_pass_test mistral5_kv_ensure_test mistral5_vision_test
  loader_test engine_session_test batch_rows_test batch_check_test batch_window_test
  between_requests_test slot_meets_test respell_bound_test console_stats_test
  program_header_tests spec_tests mxfp4_cpu_rows_test pool_stress pool_shared_test
  pool_native_test mistral5_proposal_test mistral5_pass_plan_test mistral5_residency_test
  mistral5_tp_limits_test mistral5_experts_learn_test
  mistral5_kernels_parity mistral5_sdsa_parity router_geometry_test mmvq_mx_parity
  sampler_parity sampler_rows_wide_parity moe_mxfp8_test moe_mxfp8_tile_parity
  expert_tier_test expert_tier_grow_test iq_multi_parity expert_cache_zero_order_test
  mistral5_park_test mx_vhead_parity mistral5_vision_parity
)
test_re=$(IFS='|'; echo "^(${targets[*]}|mx_vhead_3072_parity)$")
for mode in portable zen5
do
  (
    cd "$RUN/$mode"
    b=build-nano-$mode
    cmake --build "$b" --parallel 6 --target "${targets[@]}"
    ctest --test-dir "$b" -j2 --no-tests=error -L cpu -R "$test_re" --output-on-failure
    ctest --test-dir "$b" -j1 --no-tests=error -L gpu -R "$test_re" --output-on-failure
  )
done
cd "$RUN/portable"
python3 -IB tools/check_isa_isolation.py build-nano-portable
build-nano-portable/mx_vhead_parity 262144 2 3072
```

For vision, compare the encoded image and planar inputs byte for byte. The greedy comparison holds the ranking fixed and freezes the expert cache at 4,292 slots. It checks up to 256 tokens per prompt. These tests cover encoding and selected generated tokens. They do not measure general model quality.

```bash
mkdir "$RUN/pinned" "$RUN/streamed"
build-nano-portable/mistral5_vision_parity "$PACK" "$RUN/pinned" assets/basalt-lockup-dark.png
build-nano-portable/mistral5_vision_parity --stream "$PACK" "$RUN/streamed" assets/basalt-lockup-dark.png
for kind in rows planar
do
  cmp "$RUN/pinned/img0.$kind.npy" "$RUN/streamed/img0.$kind.npy"
done
python3 -B tools/greedy_identity.py "$RUN/portable/bin/basalt" "$RUN/zen5/bin/basalt" \
  --model "$PACK" --fixtures "$RUN/portable/data/bench" --tokens 256 -- \
  --gpu 0 --spec 4 --kv fp8 --max-context 65536 --max-running 1 --pool-workers 15 \
  --expert-cache 4292 --diag-tier-frozen --ram-reserve-mib 4096 --vram-reserve-mib 512 \
  --expert-profile "$RUN/portable/data/profiles/mistral5-72x512.prof" --grammar off
```

The Python tests use the dependencies in the same source revision’s `uv.lock`.

```bash
uv sync --locked --group test
.venv/bin/python -B -m pytest -p no:cacheprovider -q \
  serve/tests/test_mistral5*.py \
  serve/tests/test_{pass_counts,tool_markup_retry,chat_tool_results,vision_cache,config_schema}.py \
  serve/tests/test_{tool_order,deferred_tools,grammar,tool_result_images,context_overflow}.py \
  serve/tests/test_{prompt_progress,reasoning_effort,vision_pixel_budget}.py
cd "$KIT"
```

The two worktrees and raw logs remain under `$RUN` for inspection.
