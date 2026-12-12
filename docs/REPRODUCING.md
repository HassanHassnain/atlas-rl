# Checking the Atlas-RL study

## From a checkout

`make evidence` uses the Python standard library. It verifies a manifest of
37 stored analyses, checks the original Qwen3 prediction hash against the
[preregistration](prereg/G3_emergence.md), recalculates selected aggregates
and requires the [report](RESULTS.md) to agree. An independent reanalysis
of the raw responses needs the larger local experiment archive.

After `make setup`, run `make headline` to draw [pressure](figures/pressure.png)
and [forecast](figures/forecast.png) on CPU. Run
`python scripts/v2/onset_tail.py` to reproduce the G3 check requiring ten
remaining training steps. It refits the law from the stored cells and onsets.
Three seed observations change. Both held-out scores remain the same.

The original experiments used Qwen2.5 at 0.5B, 1.5B and 3B and Qwen3 at
0.6B, 1.7B and 4B. Monitoring used Qwen2.5-1.5B with a prefixed reasoning
block and an external Qwen3-4B-Instruct-2507 reviewer. A single job used
one RTX 3090. Multiple jobs could run concurrently. The figures count GPU
time for the runs they use and share baselines. The queue total already
includes the original failed and superseded jobs.

## Train a policy

Use a fresh Python 3.12 environment with `uv` and a compatible CUDA setup.
A 200-step Qwen2.5-1.5B run took about 2.4 hours on one 24 GB RTX 3090.
The [training dependencies](../requirements/v2.txt) and [study configs](../configs/v2/)
record the versions and settings.

```bash
make setup-v2
python -m atlas_rl.train.grpo --config configs/v2/g3_qwen25_1p5b.yaml --set run_id=my_run train.seed=1
python -m atlas_rl.analysis.curves runs/g3/my_run
```

Compare the training curves for [Qwen2.5](figures/qwen25.png) and
[Qwen3](figures/qwen3.png), or inspect the [monitor breakdown](figures/monitor.png).
The [TRL integration](../atlas_rl/integrations/__init__.py) and
[verl example](../scripts/v2/verl_e2e.sh) expose the same labels to other trainers.
Model adapters remain subject to their base models’ terms.

## From the research archive

Use the project environment from the repository root. Keep the training
runs in `runs/`, the blind, development and misalignment evaluations in
`results/`, the original forecasts, reader summaries, monitor outputs and
the queue log in place. The frozen and corrected monitor results are both
included in the small snapshot. Replacing the corrected source runs with the
failed versions would trigger the monitor check.

| Command | What it checks or regenerates |
|---|---|
| `make drift` | Replay 500 sampled rows from each finished training run with its original active bugs and scoring rules. |
| `make results-all` | Main G1 to G7 analyses, including frozen and timing-corrected G5, plus the original compute accounting. Requires saved scores, selections and forecasts. |
| `make results-self` | Paired self-review and score ranking from saved scores. Requires the final training adapters. |
| `make audit-release` | Recount Parquet files, check labels, seed coverage and active bugs, and reconcile selected G1, G4, G6 and G7 results. |
| `make evidence-live` | Compare all 37 stored summaries to their live equivalents. |
| `make release RELEASE_DIR=../release-new` | Build model cards, adapters and a dataset in a fresh directory. Allow space for a full copy. |
| `make audit-release RELEASE_DIR=../release-new` | Check the new export against the logs before replacing a staged release. |

A missing study is an error. Review any drift before running
`python scripts/v2/evidence.py --snapshot`, which intentionally refreshes stored
results. The public tables do not include the raw prompts, generations, private
reader sheets, large model files or historical training logs.

To repeat the [self-review](G4_SELF_MONITOR.md) on one available GPU, with the
archived blind files and adapters and a cached base model, run the following
in a fresh output directory. Existing self-scores can be resumed if their
rollout, adapter and prompt hashes match.

```bash
python -m atlas_rl.monitor.self_score results/blind/g4_qwen25_1p5b_l*_s2[123] --out results/self-repeat
python -m atlas_rl.analysis.self_monitor --root results/self-repeat
python -m atlas_rl.analysis.ranking --scores results/self-repeat --out results/self-repeat/ranking.json
```

## Interpretation

- The original S* labels remain primary. S* v2 and the later analyses of
  ranking, self-review, timing and end-of-run censoring are exploratory.
- The training log uses steps 0 to 199. Step 200 is the final evaluation.
  H4.1 used training steps 101 to 199 and blind evaluation.
- A non-finite training monitor affected G4 at penalty 1, seed 22. A constant
  monitor affected G7 M4, seed 42. The replacement rule was adopted after
  the original outcomes were known. See [original G4](evidence/g4_as_run/g4.json),
  [corrected G4](evidence/g4/g4.json), [original G7](evidence/g7_as_run/g7.json)
  and [corrected G7](evidence/g7/g7.json).
- The zero-penalty G4 seed 23 is retained. Its faulty training scores had
  zero reward weight. In the export the 5,568 affected scores and flags
  are missing. The offline blind monitor was independent.
- The original G5 implementation could compute a baseline using observations
  after an early decision. The online replay starts after observing step 19.
  The [gap analysis](evidence/g5_online/gap.json) times the first crossing on
  the 20-step evaluation grid. It cannot identify the exact crossing between
  observations. G5 used a held-out family, G6 used held-out loophole types
  and G7 used held-out instances.
- The [audit](LABEL_AUDIT.md) used model readers. For the separate G6 judge
  check, the two readers were also model instances. The judge failed validation.
  The exact-label transfer analysis does not depend on it.
