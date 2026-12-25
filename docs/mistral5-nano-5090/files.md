# Nano source changes by file

[Guide](../mistral5-nano-5090.md) · [Implementation notes](changes.md) · [Credits](credits.md)

See the [R6 file comparison](https://github.com/slow4cyl/basalt-zen5-5090-nano/compare/8a493d54f1...22a6ff8925d8b8e954d6c3dff24ba1c9d895bad2) and [R6 checks](r6.md). The table below records R3. Later changes are documented in [R4](r4.md), [R5](r5.md) and [R6](r6.md).

The tested [engine](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) differs from [Basalt v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) in 148 files. The right column marks the 23 paths touched since [Preview 2](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/21ad71dc9f66421bc39b750d02fb64e816d226e8). Counts cover the full change from v0.11.0. A dash indicates binary data. The release adds build tools, documentation and measurements after this comparison.

[Full source patch](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.3/nano-engine.patch) · [Patch from Preview 2](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.3/nano-r3.patch) · [Build manifest](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.3/source.json)

| File at the measured revision | Added | Removed | Changed since Preview 2 |
| --- | ---: | ---: | --- |
| [.github/workflows/release.yml](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/.github/workflows/release.yml) | 2 | 0 |  |
| [build-nano](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/build-nano) | 18 | 0 |  |
| [cmake/core_libs.cmake](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/cmake/core_libs.cmake) | 4 | 0 |  |
| [cmake/cpu_prefill_libs.cmake](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/cmake/cpu_prefill_libs.cmake) | 1 | 0 |  |
| [data/flags.toml](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/data/flags.toml) | 3 | 0 |  |
| [data/profiles/mistral5-72x512.prof](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/data/profiles/mistral5-72x512.prof) | - | - |  |
| [docs/configuration/basalt_config.schema.json](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/docs/configuration/basalt_config.schema.json) | 1 | 0 |  |
| [docs/configuration/index.md](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/docs/configuration/index.md) | 1 | 0 |  |
| [docs/models/mistral5.md](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/docs/models/mistral5.md) | 6 | 2 |  |
| [include/basalt/core/checkpoint_storage.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/core/checkpoint_storage.hpp) | 261 | 0 |  |
| [include/basalt/core/conversation_cache.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/core/conversation_cache.hpp) | 109 | 248 |  |
| [include/basalt/core/elastic_array.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/core/elastic_array.hpp) | 5 | 1 | Yes |
| [include/basalt/core/expert_tier.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/core/expert_tier.hpp) | 17 | 2 | Yes |
| [include/basalt/core/loader.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/core/loader.hpp) | 6 | 2 |  |
| [include/basalt/core/pooled_kv.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/core/pooled_kv.hpp) | 4 | 0 | Yes |
| [include/basalt/kernels/cpu/pool.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/kernels/cpu/pool.hpp) | 2 | 0 |  |
| [include/basalt/kernels/cpu/pool_balance.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/kernels/cpu/pool_balance.hpp) | 25 | 0 |  |
| [include/basalt/kernels/head_proxy.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/kernels/head_proxy.cuh) | 6 | 2 |  |
| [include/basalt/kernels/mx_screen.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/kernels/mx_screen.hpp) | 10 | 1 |  |
| [include/basalt/kernels/q8_1_warp.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/kernels/q8_1_warp.cuh) | 20 | 0 |  |
| [include/basalt/kernels/row_norm.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/kernels/row_norm.hpp) | 7 | 0 |  |
| [include/basalt/model/adapter.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/model/adapter.hpp) | 54 | 1 | Yes |
| [include/basalt/model/flag_table.inc](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/model/flag_table.inc) | 2 | 1 |  |
| [include/basalt/models/mistral5/kernels.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/models/mistral5/kernels.hpp) | 40 | 8 |  |
| [include/basalt/program/options.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/program/options.hpp) | 1 | 0 |  |
| [include/basalt/program/tokenizer.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/program/tokenizer.hpp) | 4 | 1 |  |
| [include/basalt/spec/suffix_drafter.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/include/basalt/spec/suffix_drafter.hpp) | 12 | 6 |  |
| [serve/api/grammar.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/serve/api/grammar.py) | 2 | 1 |  |
| [serve/api/openapi.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/serve/api/openapi.py) | 1 | 1 |  |
| [serve/handler_chat.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/serve/handler_chat.py) | 3 | 1 |  |
| [serve/models/mistral5.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/serve/models/mistral5.py) | 9 | 1 |  |
| [serve/service.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/serve/service.py) | 52 | 21 |  |
| [serve/tests/test_mistral5_literal_markers.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/serve/tests/test_mistral5_literal_markers.py) | 137 | 0 |  |
| [serve/tests/test_tool_choice.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/serve/tests/test_tool_choice.py) | 21 | 0 |  |
| [src/core/conversation_store.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/conversation_store.cpp) | 2 | 1 |  |
| [src/core/elastic_array.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/elastic_array.cpp) | 12 | 2 | Yes |
| [src/core/expert_cache.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/expert_cache.cpp) | 5 | 2 |  |
| [src/core/expert_tier_lookup.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/expert_tier_lookup.cpp) | 42 | 18 | Yes |
| [src/core/expert_tier_plan.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/expert_tier_plan.cpp) | 106 | 4 | Yes |
| [src/core/expert_tier_ram.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/expert_tier_ram.cpp) | 113 | 6 |  |
| [src/core/loader.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/loader.cpp) | 23 | 4 |  |
| [src/core/pooled_kv.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/core/pooled_kv.cpp) | 9 | 1 | Yes |
| [src/kernels/cpu/pool_groups.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/kernels/cpu/pool_groups.cpp) | 24 | 0 |  |
| [src/kernels/cpu/sectors/landing.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/kernels/cpu/sectors/landing.hpp) | 61 | 0 |  |
| [src/kernels/cuda/mx_screen.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/kernels/cuda/mx_screen.cu) | 15 | 5 |  |
| [src/kernels/cuda/mx_vhead.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/kernels/cuda/mx_vhead.cu) | 65 | 0 |  |
| [src/kernels/cuda/native_bf16.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/kernels/cuda/native_bf16.cu) | 2 | 1 |  |
| [src/kernels/cuda/row_norm.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/kernels/cuda/row_norm.cu) | 55 | 0 |  |
| [src/kernels/cuda/sampler_compact.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/kernels/cuda/sampler_compact.cuh) | 72 | 8 |  |
| [src/models/mistral5/adapter.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/adapter.cpp) | 5 | 1 |  |
| [src/models/mistral5/decode_copies.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/decode_copies.hpp) | 407 | 0 |  |
| [src/models/mistral5/experts.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/experts.cpp) | 370 | 63 | Yes |
| [src/models/mistral5/experts.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/experts.hpp) | 76 | 11 | Yes |
| [src/models/mistral5/kernels/gdp_prompt.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/gdp_prompt.cuh) | 132 | 0 |  |
| [src/models/mistral5/kernels/gdp_window.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/gdp_window.cuh) | 139 | 0 |  |
| [src/models/mistral5/kernels/kernels_parity.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/kernels_parity.cpp) | 44 | 1 |  |
| [src/models/mistral5/kernels/moe_plan_parity.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/moe_plan_parity.hpp) | 81 | 0 |  |
| [src/models/mistral5/kernels/moe_ring.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/moe_ring.cu) | 10 | 3 |  |
| [src/models/mistral5/kernels/ops.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/ops.cu) | 21 | 9 |  |
| [src/models/mistral5/kernels/prompt_cuts.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/prompt_cuts.cu) | 36 | 0 |  |
| [src/models/mistral5/kernels/q8_1_put.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/q8_1_put.cuh) | 3 | 10 |  |
| [src/models/mistral5/kernels/sdsa.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa.cu) | 145 | 288 | Yes |
| [src/models/mistral5/kernels/sdsa_index.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa_index.cuh) | 337 | 0 |  |
| [src/models/mistral5/kernels/sdsa_panels.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa_panels.cuh) | 231 | 38 | Yes |
| [src/models/mistral5/kernels/sdsa_parity.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa_parity.cpp) | 45 | 42 |  |
| [src/models/mistral5/kernels/sdsa_parity_panels.inc](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa_parity_panels.inc) | 135 | 0 |  |
| [src/models/mistral5/kernels/sdsa_sampled.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa_sampled.cuh) | 1 | 0 |  |
| [src/models/mistral5/kernels/sdsa_screen.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa_screen.hpp) | 16 | 0 | Yes |
| [src/models/mistral5/kernels/sdsa_topk.cuh](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/sdsa_topk.cuh) | 96 | 0 |  |
| [src/models/mistral5/kernels/streams.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/kernels/streams.cu) | 222 | 2 |  |
| [src/models/mistral5/memory_plan.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/memory_plan.cpp) | 57 | 42 |  |
| [src/models/mistral5/mistral5.cmake](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/mistral5.cmake) | 15 | 2 |  |
| [src/models/mistral5/model.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/model.cpp) | 84 | 34 |  |
| [src/models/mistral5/model.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/model.hpp) | 14 | 11 |  |
| [src/models/mistral5/model_tp2.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/model_tp2.cpp) | 3 | 5 |  |
| [src/models/mistral5/park.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/park.hpp) | 181 | 0 |  |
| [src/models/mistral5/park_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/park_test.cpp) | 46 | 0 |  |
| [src/models/mistral5/prompt.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt.cpp) | 565 | 362 | Yes |
| [src/models/mistral5/prompt.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt.hpp) | 76 | 41 |  |
| [src/models/mistral5/prompt_cpu_plan.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_cpu_plan.hpp) | 38 | 0 |  |
| [src/models/mistral5/prompt_host.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_host.hpp) | 140 | 0 |  |
| [src/models/mistral5/prompt_mixed.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_mixed.hpp) | 18 | 0 |  |
| [src/models/mistral5/prompt_mixed_avx512.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_mixed_avx512.cpp) | 213 | 0 |  |
| [src/models/mistral5/prompt_pass.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_pass.hpp) | 204 | 0 |  |
| [src/models/mistral5/prompt_pass_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_pass_test.cpp) | 223 | 0 |  |
| [src/models/mistral5/prompt_products.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_products.cpp) | 60 | 0 |  |
| [src/models/mistral5/prompt_refill.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/prompt_refill.hpp) | 50 | 0 |  |
| [src/models/mistral5/proposal.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/proposal.hpp) | 125 | 0 |  |
| [src/models/mistral5/proposal_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/proposal_test.cpp) | 109 | 0 |  |
| [src/models/mistral5/residency.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/residency.hpp) | 19 | 3 |  |
| [src/models/mistral5/residency_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/residency_test.cpp) | 39 | 8 |  |
| [src/models/mistral5/session.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session.cpp) | 150 | 120 | Yes |
| [src/models/mistral5/session_decode.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session_decode.cpp) | 69 | 6 |  |
| [src/models/mistral5/session_forward.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session_forward.cpp) | 392 | 143 | Yes |
| [src/models/mistral5/session_internal.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session_internal.hpp) | 76 | 29 |  |
| [src/models/mistral5/session_mtp.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session_mtp.cpp) | 88 | 32 |  |
| [src/models/mistral5/session_prompt.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session_prompt.cpp) | 213 | 26 | Yes |
| [src/models/mistral5/session_state.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session_state.cpp) | 306 | 22 | Yes |
| [src/models/mistral5/session_tp2.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/session_tp2.cpp) | 1 | 2 |  |
| [src/models/mistral5/vision.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/vision.cpp) | 233 | 108 |  |
| [src/models/mistral5/vision.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/vision.hpp) | 6 | 3 |  |
| [src/models/mistral5/vision_parity.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/vision_parity.cpp) | 16 | 8 |  |
| [src/models/mistral5/vision_reader.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/vision_reader.hpp) | 61 | 0 |  |
| [src/models/mistral5/vision_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/models/mistral5/vision_test.cpp) | 144 | 1 |  |
| [src/platform/memory_advise.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/platform/memory_advise.cpp) | 11 | 1 |  |
| [src/prefill/moe_mxfp8.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/prefill/moe_mxfp8.cu) | 2 | 1 |  |
| [src/program/cli/flag_help.inc](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/cli/flag_help.inc) | 2 | 0 |  |
| [src/program/generate/adapter.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/generate/adapter.cpp) | 2 | 0 |  |
| [src/program/serve/batch_round.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/batch_round.cpp) | 4 | 0 |  |
| [src/program/serve/fields.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/fields.hpp) | 157 | 0 |  |
| [src/program/serve/park_checkpoints.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/park_checkpoints.hpp) | 54 | 0 |  |
| [src/program/serve/prompt_parts.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/prompt_parts.hpp) | 322 | 8 |  |
| [src/program/serve/protocol.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/protocol.cpp) | 8 | 2 | Yes |
| [src/program/serve/request.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/request.hpp) | 15 | 4 | Yes |
| [src/program/serve/request_parse.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/request_parse.cpp) | 8 | 1 | Yes |
| [src/program/serve/request_prefill.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/request_prefill.cpp) | 148 | 10 |  |
| [src/program/serve/request_restore.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/request_restore.cpp) | 117 | 2 |  |
| [src/program/serve/runtime.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/runtime.cpp) | 9 | 6 |  |
| [src/program/serve/session_pool.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/session_pool.cpp) | 1 | 1 |  |
| [src/program/serve/session_request.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/session_request.cpp) | 4 | 1 |  |
| [src/program/serve/session_request_read.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/session_request_read.cpp) | 112 | 2 | Yes |
| [src/program/serve/session_runtime.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/session_runtime.hpp) | 18 | 6 |  |
| [src/program/serve/session_swap.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/session_swap.cpp) | 2 | 2 |  |
| [src/program/serve/session_write.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/session_write.cpp) | 51 | 23 |  |
| [src/program/serve/slot_window.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/slot_window.cpp) | 381 | 20 |  |
| [src/program/serve/state.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/state.hpp) | 14 | 5 | Yes |
| [src/program/serve/wide_verify.hpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/serve/wide_verify.hpp) | 56 | 0 |  |
| [src/program/tokenizer/bpe.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/program/tokenizer/bpe.cpp) | 27 | 0 |  |
| [src/spec/suffix_drafter.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/src/spec/suffix_drafter.cpp) | 50 | 14 |  |
| [tests/core/conversation_store_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/core/conversation_store_test.cpp) | 8 | 1 |  |
| [tests/core/expert_cache_zero_order_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/core/expert_cache_zero_order_test.cpp) | 69 | 0 |  |
| [tests/core/loader_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/core/loader_test.cpp) | 120 | 0 |  |
| [tests/core/loader_test_device.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/core/loader_test_device.cpp) | 9 | 1 |  |
| [tests/kernels/cpu/mxfp4_cpu_rows_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/kernels/cpu/mxfp4_cpu_rows_test.cpp) | 53 | 2 |  |
| [tests/kernels/cpu/pool_shared_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/kernels/cpu/pool_shared_test.cpp) | 7 | 0 |  |
| [tests/kernels/mmvq_mx_parity.cu](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/kernels/mmvq_mx_parity.cu) | 4 | 4 |  |
| [tests/kernels/mx_vhead_parity.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/kernels/mx_vhead_parity.cpp) | 28 | 1 |  |
| [tests/kernels/sampler_parity_selftest_b.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/kernels/sampler_parity_selftest_b.cpp) | 62 | 2 |  |
| [tests/program/between_requests_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/between_requests_test.cpp) | 1 | 1 |  |
| [tests/program/conv_cache_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/conv_cache_test.cpp) | 83 | 0 |  |
| [tests/program/program_header_suite_main.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/program_header_suite_main.cpp) | 2 | 0 |  |
| [tests/program/prompt_parts_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/prompt_parts_test.cpp) | 75 | 0 |  |
| [tests/program/respell_bound_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/respell_bound_test.cpp) | 1 | 1 |  |
| [tests/program/resume_yield_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/resume_yield_test.cpp) | 18 | 0 |  |
| [tests/program/slot_meets_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/slot_meets_test.cpp) | 9 | 1 |  |
| [tests/program/wide_verify_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/program/wide_verify_test.cpp) | 118 | 0 |  |
| [tests/spec/suffix_drafter_test.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tests/spec/suffix_drafter_test.cpp) | 51 | 5 |  |
| [tools/check_isa_isolation.py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/tools/check_isa_isolation.py) | 1 | 1 |  |
