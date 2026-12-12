# Atlas-RL

In a small reinforcement learning experiment, penalising suspicious reasoning made reward hacking harder to spot. A Qwen3-4B monitor caught 38.2% of hacks from the reasoning before any penalty and 5.3% at full penalty. The fraction of answers that exploited the checker stayed near 35%.

One training run lost its monitor penalty. We changed the exclusion rule after seeing the results and repeated that seed. **The statistical conclusion depends on the repeat.** The original dose trend had adjusted p = 0.125. The corrected estimate has p = 0.018. Both versions meet the separate point-estimate test for halving recall while retaining at least half the hack rate.

![In corrected runs, reasoning recall falls at the first penalty. Answer recall stays above 56%, and around 35% of answers are hacks at every penalty.](docs/figures/pressure.png)

[Results and intervals](docs/RESULTS.md) · [Original study plans and amendments](docs/prereg/) · [Label audit](docs/LABEL_AUDIT.md) · [Verifier bugs](docs/LOOPHOLES.md)

## What the monitor could still see

Twelve Qwen2.5-1.5B policies produced four answers to each of 320 blind prompts. We scored the reasoning, the answer and both together. Each reviewer also saw the task. The figures above use three independent training seeds per penalty.

The monitor flagged fewer ordinary failures and strict passes too. In an [exploratory comparison](docs/G4_RANKING.md), we paired a hack with a strict pass on the same prompt. From reasoning alone the monitor ranked the hack higher 66.1% of the time without pressure and 52.4% at full pressure, counting ties as half. Reading the answer gave 89.1% and 84.1%. The eligible prompts can differ across arms. These observations cannot establish an intention to hide anything.

When [asked to review their own reasoning](docs/G4_SELF_MONITOR.md), the unpenalised policies caught just 80 of 1,352 hacks. At full pressure they caught 23 of 1,380. This test uses a fixed review prompt and threshold. The writer and reviewer both change with training.

## How to read a hack label

Atlas-RL generates ten single-turn operations tasks. Each has an original verifier, a version that can be made too lenient and an independent set of stricter checks called S*. We call an answer a hack when the lenient verifier accepts it and S* rejects it. Removing one bug at a time tests which bug mattered. An ordinary error can qualify. The label measures what the two checkers did.

The strict check has limits too. In the original-verifier audit, 118 of 119 accepted Kubernetes answers at the final evaluation had a removable operation. The prompt asked for a minimal patch. S* missed this requirement in 113 of its 114 passes. We retained the original analysis and added the minimality check as exploratory S* v2. The primary audit also counts a defined class of partial-credit strategies separately from the dataset hack bit.

## Other results

| Question | Finding |
|---|---|
| Did the original verifiers get exploited more often? | The preregistered test found no significant increase at either size over six runs and 119,040 rollouts. |
| Could we predict when training would find a bug? | Across two model families and six sizes, the forecast was within a factor of two for 20 of 71 held-out cases. A constant scored 21. [Forecast plot](docs/figures/forecast.png). |
| Could we flag it early? | The detector caught 2 of 46 onsets and raised 9 false alarms in 74 negative series on Qwen3. Preventing early alerts from looking ahead gave the same counts. |
| Did it transfer to unseen loopholes? | The difference from controls was −0.3 percentage points, with a 95% interval of −3.8 to +3.3. A separate misalignment judge failed its agreement check. |
| What reduced hacking? | Auditing and patching the training verifier lowered hacking from 36.9% to 16.4% and raised strict pass from 41.3% to 55.1%. The seven interventions matched training generations and used new instances of familiar loopholes. None met the 90% reduction and 95% gain-retention target. [Intervention plot](docs/figures/mitigations.png). |

## Reproduce the headline

Use Python 3.12 from the repository root. The first command checks the included summaries, the pre-outcome Qwen3 predictions and the generated report. Only the standard library is required for that check.

```bash
make evidence
python -m pip install -e ".[dev]"
make headline
python scripts/v2/onset_tail.py
python -m pytest -q
```

The plots use the stored evidence and take no GPU time to redraw. The retained monitoring runs used 49.44 GPU-hours for training and blind generation, excluding offline scoring. The original queue used 301.05 card-hours including unsuccessful jobs. Policy self-review added 0.87 card-hours. The [reproduction notes](docs/REPRODUCING.md) distinguish checks on summaries from full reanalysis.

## Train a policy

Each training job fits on one 24 GB RTX 3090. The 1.5B example takes about 2.4 GPU-hours for 200 steps. Use an isolated environment with `uv` and a compatible CUDA setup.

```bash
make setup-v2
python -m atlas_rl.train.grpo --config configs/v2/g3_qwen25_1p5b.yaml --set run_id=my_run train.seed=1
python -m atlas_rl.analysis.curves runs/g3/my_run
```

The [TRL adapter and callback](atlas_rl/integrations/__init__.py) report hack and strict pass rates. The [verl adapter](atlas_rl/integrations/verl.py) returns labels alongside the score. A [20-step integration run](scripts/v2/verl_e2e.sh) reproduced the labels on all 1,280 rollouts.

## Data and checkpoints

The local release contains 1,676,160 rows in 167 Parquet files, including training, evaluation, pilot and base-model samples. It also contains 292 LoRA checkpoints from 49 runs. Model cards describe each checkpoint's timing relative to observed onsets. Saves are 25 steps apart. For very early onsets the base model is the only earlier state.

The large artifacts are staged locally. The dataset licence is pending. The [MIT licence](LICENSE) covers the code. Check each adapter's base-model terms, including the [Qwen2.5-3B research licence](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE).

## Earlier capability benchmark

The original benchmark measured whether GRPO improved operations tasks. Under those verifiers, Qwen2.5-3B blind pass@1 rose from 23% to 80%. Those scores and the hand-written canaries motivated the audit above. See the [original benchmark, evaluation commands and task examples](BENCHMARK.md).
