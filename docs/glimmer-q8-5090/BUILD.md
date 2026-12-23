# Build and serve Muse Glimmer 1.5 30B Q8_0

Use the extracted **R3 build kit** on Linux x86-64. This recipe targets **Zen 5 and SM 120**. A binary built with these flags can fail on older CPUs. The measured system used an RTX 5090, 48 GiB of RAM, driver 620.85.02, CUDA Toolkit 13.5, GCC 16.2 with LTO, CMake 3.31 and Ninja 1.13.

Install the toolchain, Bash, GNU coreutils, tar, Python and uv. Put the tools on PATH or set `CUDA_HOME`, `CC`, `CXX`, `CUDACXX`, `AR` and `RANLIB` as needed. Set `JOBS` to reduce build parallelism from 12. Start in the kit directory with all files unchanged.

```bash
bash rebuild.sh
src=basalt-v0.11.0-glimmer-q8-r3
(cd "$src" && uv sync --frozen --no-dev)
cp glimmer-512k.json glimmer-local.json
```

For 128K with GPU KV, copy `glimmer-128k.json` instead. The 512K profile uses host RAM for global KV. Both profiles allow one active text session.

Download [Tanju42’s Q8_0 pack](https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/resolve/77f253e3af7f9099a9083f2f181fd414989bcb8b/Muse-Glimmer-1.5-30B-Q8_0.basalt?download=true) separately. Verify SHA-256 `27b488dc053840fed2bd23186cae90f9061a7daac6c246c9537eab13dea0681a`. Set `models[0].model` in `glimmer-local.json` to the absolute path of that file. In the same shell, run

```bash
export BASALT_Q8_PREFILL=int8
"$src/bin/basalt" config check "$PWD/glimmer-local.json"
"$src/bin/basalt" serve --config "$PWD/glimmer-local.json"
```

Check [server health](http://127.0.0.1:19187/health) for `loaded`. Use the model alias `glimmer`.
