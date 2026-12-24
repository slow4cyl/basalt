# Mistral 5 Nano release figures

Use Python 3.11 or newer with Pillow and FreeType built with WOFF2 support. The release images used Pillow 13.0.0. Run the command below from `docs/mistral5-nano-5090`. Turn off any virtual environment used by the engine before installing a different Pillow version for these figures. The renderer reads the [Basalt mark](https://github.com/jesdga95/basalt/blob/a6fe1b60616c838cd158c242befae42fd6df29f6/assets/basalt-mark.svg) and the two [Geist](https://github.com/vercel/geist-font) fonts bundled in `serve/web/fonts`. The font license is in that directory. The banner draws a new set of hexagonal columns with a fixed seed.

```bash
python3 render.py --source ../.. --measurements measurements.json --decode decode.json --context context.csv --out images
```

The wide images are 2,152 pixels across. Use the 724-pixel phone images in a `picture` element with a 700-pixel breakpoint. The renderer checks the width of values and labels. It does not need CUDA, weights or network access.

## Data and calculations

- **Speed** uses `decode.json`. Each cell is the arithmetic mean of the two reported `tok_s` values for that task and build, rounded only for display. Each task uses the same zero-based scale. The bars describe the observed runs, with no test of statistical significance. To regenerate the input, use `python3 collect.py "$P1" "$Z1" "$Z2" "$P2" > decode.json` with the four unmodified Basalt benchmark JSON files in run order. The output retains the input digests and rates without model paths.
- **Context** reads the 18 rows of `context.csv` from the Zen 5 build. Each task ran once per length. The equally spaced positions show the nine tested input lengths in order. Each rate uses generated tokens divided by generation time. Draft acceptance is the fraction of offered draft tokens that the verifier accepted. Repeated filler can change this fraction.
- **Latency** uses `followups.pairs` in `measurements.json`, preserving request order. Each dot shows the earlier time minus the updated time to first visible text, in milliseconds. The median is taken over those differences. Rows with zero cached tokens are included.
- **Service** uses `generation.combined.after`. Generation speed divides total output tokens by total engine generation seconds. The first streamed text may be reasoning. The visible answer starts with the first non-whitespace response content. Each timing is the median across requests.
- **Memory** uses `memory`. The two CPU index panels use the same scale. The separate GPU panel shows the sampled peak across the application run. All three scales start at zero.
- **Prefill** uses all of `fixed_replay.progress`, in order. The first observation is at 32,768 tokens. The final point includes the whole prompt. The rate divides its length by its total reading time.

The last four figures use earlier profiled builds on one machine. The build identities and settings are recorded in `measurements.json`. Those runs are separate from the portable and Zen 5 builds in the speed chart.
