# Basalt #4112 · Full warmed Nano assistant comparison

These are the results behind the [review response](https://github.com/jesdga95/basalt/pull/4112#issuecomment-8014072368). Both engines scored 491,059 assistant positions from all 417 conversations, with 8,637 different top choices (1.759%). All three paired 95% intervals include zero. The comparison does not establish quality equivalence or identical generations.

## Recompute the three intervals

Run in this directory with Python 3 and its standard library. The original calculation used CPython 3.14 on Linux. The calculation needs only [paired.csv](paired.csv) and [bootstrap.py](bootstrap.py). It takes no weights, prompts, GPU or network access.

```sh
python3 -B bootstrap.py paired.csv --draws 2000 --seed 0
python3 -B verify.py
```

The first command recomputes the point estimates, paired standard errors and percentiles. The second checks the counts, both native reports, the full-precision results of the earlier calculation and the host counters.

| Metric | Main | #4112 | Paired change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Mean KLD, nats | 0.0310977 | 0.0310899 | −0.0000078 | [−0.0000854, +0.0000698] |
| Top-1 agreement | 94.4058% | 94.4265% | +0.0208 pp | [−0.0153, +0.0563] pp |
| PPL ratio to reference | 1.03316 | 1.03319 | +0.0030% relative | [−0.0208%, +0.0269%] |

Each CSV row is a zero-based conversation index in the original reference order, with both builds on the same row. The sums retain Python floating-point precision. For each resample, draw 417 such pairs with replacement, sum each column and calculate the metrics from the pooled counts. This weights positions equally within each resample. A single Python `random.Random(0)` produces 2,000 consecutive `choices` draws. The two endpoints use `statistics.quantiles(n=40, method="inclusive")`.

- `rows` is the number of scored assistant positions. Divide each `*_kl_sum` and `*_top1_matches` by the summed row count. Multiply agreement by 100 for percentage points. Both deltas are PR minus main.
- `changed_top1` counts disagreements between engines. Each engine’s match count compares it to the reference. Their difference cannot recover the number of changed tokens.
- `targets` counts scored targets present in the reference top K. It equals `rows` in this run. For each engine, exponentiate the difference between its `*_nll_sum` and `reference_nll_sum` divided by the target count to recover the PPL ratio. For relative change the same reference cancels. The script returns `exp((pr_nll_sum - base_nll_sum) / targets) - 1` as a fraction. Multiply by 100 to compare with the table.
- `*_missing_ids` counts reference IDs absent from the engine’s top 256. The scorer uses the separately reported target log probability for a missing target, and the minimum engine log probability in the row for a missing non-target. This is Basalt’s bounded top-K estimate.

## Source and native summaries

| Arm | Source revision | Local engine stamp | Native JSON | Logging-only difference |
| --- | --- | --- | --- | --- |
| Main | [e88502193a](https://github.com/jesdga95/basalt/commit/e88502193aae205ef34a97ddb508ad88b7b9df99) | `a8eb187580` | [base.json](base.json) | [base.patch](base.patch) |
| #4112 | [218980adf1](https://github.com/slow4cyl/basalt/commit/218980adf1b34c9830cf01cc672956a91ecd8b77) | `81987979c6` | [4112.json](4112.json) | [4112.patch](4112.patch) |

The top-level `commit` is the main benchmark driver in both summaries. The nested `engine_info.commit` is the local measurement build, with the linked counter log added to `Session::expert_counts()`. Those local commit IDs are identifiers from the run. The diffs apply to the two public revisions. Only absolute filesystem paths in the native JSON have been shortened to filenames or replaced with `$PACK`, `$DATA` and `$LOG`. Numerical fields are unchanged. Native uncertainties describe each run individually. Use the pairs for uncertainty in a difference.

The runs used a single RTX 5090 at 600 W, CUDA 13.5.79, Linux x86-64, EPYC 4585PX, 48 GB RAM, FP8 KV and the same NemoChonk Nano 95B A7B Heretic MXFP4 MTP pack. The [assistant reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/0213ca223ffee2d55c5059f597eb51868a8d8585/mistral5-nano-preview) is stock Mistral 5 Nano Preview. The absolute scores include this model difference. These are warmed quality measurements only.

| Input | SHA-256 |
| --- | --- |
| `NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt` | `fa971b9b3335488ff39688beb3fbdb8372d37e76cc4e7163caddd52348c4bdf3` |
| `ref_mistral5_nano_assistant.safetensors` | `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76` |
| `data/bench/mistral5/conv.ids` | `caf39b5b4f96be6e8f42c55e97af6411da302e1fe06eea0ebf900adc2ffe1474` |
| `data/profiles/mistral5-72x512.prof` | `cdf612de5557e82b5e2d85d77dc5cb4e9e4642aba41a73df6ec0a37d00ef89dd` |

## How the warmed run worked

[The adapter](warmed.py) is the measurement script with paths supplied by environment variables. It ran #4112 first and main second, once each in separate processes. For each engine it sent `STATS`, then `GEN 640 temperature=0 seed=3678` with the conversation fixture. The continuations differed. Promotion history can therefore differ. The main benchmark driver then scored the full assistant reference in the same engine process, without `--smoke`. For the 27 initial scoring offsets above 319, both engines started teacher forcing at `304 + (p % 16)` to preserve alignment and avoid reclaiming copies for staging. Extra forced positions are excluded from assistant scoring. The native reference and target IDs stayed unchanged.

[The counter table](counters.csv) has one warmup and 417 scoring requests per arm. `shift_rows` is the number of extra forced positions. Start and end are snapshots for each request’s decode interval. Prompt work can raise cumulative tier counts between intervals. Both engines initially reported 4,901 slots. After warmup main stayed at 4,901 and the candidate at 6,616. The temporary copy counter increased in every candidate scoring interval, totaling 9,841,956 hits during those intervals. Cumulative hits rose from 6,344 just after warmup to 10,659,038 at the end. Main has no temporary path and logs zero in that column. All peer counters stayed at zero. This machine cannot check second-card behavior.

## Optional new engine run

The CSV suffices to repeat the statistics. Running the engines additionally requires the pack, reference and the [Basalt build prerequisites](https://github.com/jesdga95/basalt/tree/e88502193aae205ef34a97ddb508ad88b7b9df99). These Bash commands assume an existing Basalt Git checkout at `$REPO` containing the two source revisions, absolute paths in `$PACK` and `$REF`, and a new scratch directory at `$WORK`. Start from this evidence directory. Run the builds and GPU work serially.

```bash
set -eu
EVIDENCE=$PWD
A=e88502193aae205ef34a97ddb508ad88b7b9df99
B=218980adf1b34c9830cf01cc672956a91ecd8b77
mkdir -p "$WORK"
git -C "$REPO" worktree add --detach "$WORK/driver" "$A"
git -C "$REPO" worktree add --detach "$WORK/base" "$A"
git -C "$REPO" worktree add --detach "$WORK/4112" "$B"
for arm in base 4112; do
  git -C "$WORK/$arm" apply "$EVIDENCE/$arm.patch"
done
for arm in driver base 4112; do
  target=basalt
  if [ "$arm" = driver ]; then target=basalt-bench; fi
  cmake -G Ninja -S "$WORK/$arm" -B "$WORK/build-$arm" \
    -DBASALT_MODELS=mistral5 -DCMAKE_BUILD_TYPE=Release -DBASALT_PYTHON_ENV=OFF \
    -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=120-real
  cmake --build "$WORK/build-$arm" --target "$target"
done

export PACK REF
export BENCH="$WORK/driver/bin/basalt-bench" DATA="$WORK/driver/data"
export BASE="$WORK/base/bin/basalt" CANDIDATE="$WORK/4112/bin/basalt"
export CUDA_VISIBLE_DEVICES=0 OUTPUT="$WORK/results"
chmod +x warmed.py
python3 -B warmed.py 4112 base
python3 -B extract.py "$OUTPUT/quality" "$REF" "$OUTPUT/paired.csv"
python3 -B counters.py "$OUTPUT/quality" "$OUTPUT/counters.csv"
python3 -B bootstrap.py "$OUTPUT/paired.csv" --draws 2000 --seed 0
```

A rebuild with the patches applied directly will carry different engine stamps. The original stamps came from local measurement commits. Results here apply to the measured revisions and placement only. The adapter checks that temporary copies actually became active and the two arms started with matching placement. The extractor verifies aligned positions, target IDs, score-file boundaries, the reference digest and both native summaries before writing the CSV. It accepts uncompressed score files or `quality_rows.txt.zst` via the `zstd` executable on Linux. The package excludes raw score files, prompt and output token sequences, model weights and reference tensors.
