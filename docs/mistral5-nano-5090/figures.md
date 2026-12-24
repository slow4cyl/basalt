# Recreate the release charts

[Release guide](../mistral5-nano-5090.md) · [How we measured](validation.md)

Run this from the source root with Python 3.11 or later, Pillow and FreeType with WOFF2 support. The renderer uses Basalt’s mark and the Geist fonts in the checkout. It reads local measurements only. It needs neither weights nor a GPU.

~~~bash
guide=docs/mistral5-nano-5090
python3 "$guide/render.py" --source . --measurements "$guide/measurements.json" \
  --decode "$guide/decode.json" --context "$guide/context.csv" --out figures
~~~

The renderer emits a 2,152-pixel desktop version and a 724-pixel phone version. The source guide selects the phone graphic at 700 pixels and below. The header art uses a repeatable arrangement of hexagonal columns.

| Figure | Inputs and calculation |
| --- | --- |
| Server | `measurements.json` contains individual timings and token counts for two 20-request panels. The server graphic uses `generation`, the unseeded panel. Decode time excludes input processing. |
| Context | `context.csv` lists measured positions in test order. Axis labels are discrete lengths. Throughput uses tokens divided by elapsed decode seconds, and acceptance uses accepted drafts divided by proposed drafts. |
| Memory | `measurements.json` gives permanent homes per layer and the active GPU KV pool from the two startup logs. Temporary copies are excluded. |
| Builds | `decode.json` gives the arithmetic mean per fixture and build. See `benchmarks.json` for individual results. To recreate the summary, pass the four original result files to `collect.py` in portable, Zen 5, Zen 5, portable order. |

The chart data comes from the same tested engine revision. Service, benchmark and context runs use different generation settings. Comparing their absolute speeds does not isolate the effect of a compiler flag.

## Upstream comparison

Use the [release branch](https://github.com/slow4cyl/basalt/tree/release/mistral5-nano-5090) for this later comparison. Run `python3 docs/mistral5-nano-5090/upstream_chart.py` from the source root. This reads the [paired results](upstream-results.json) and writes `images/upstream-web.png` and `images/upstream-phone.png` beside the script. The release and stock rates are arithmetic means. The bars compare those means using one common percentage scale centered on zero. See [the benchmark procedure](upstream.md).
