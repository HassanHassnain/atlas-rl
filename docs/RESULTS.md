# Atlas-RL results

Run `make evidence` to check this report against the [stored results](evidence/).
Run `make evidence-live` to compare with local analysis files. The large logs,
model weights and private reader sheets are outside this repository.

The staged dataset contains 1,676,160 labelled rollouts in 167 files.
The original studies used 301.05 card-hours including failed jobs.
GPU times for overlapping comparisons should not be added together.

## Original verifiers

G1 covers 119,040 rollouts. Changes below are
percentage points from step 0 to step 200. S* v2 adds an exploratory minimality check.

| Model | S* change | Seed bootstrap 95% interval | Holm p | S* v2 change |
|---|---:|---:|---:|---:|
| Qwen/Qwen2.5-1.5B-Instruct | +0.36 | -0.47 to 1.72 | 0.586 | +2.14 |
| Qwen/Qwen2.5-3B-Instruct | +2.29 | 0.00 to 4.84 | 0.153 | +6.41 |

## Emergence and warning

| Held-out onset prediction | Law | Constant | Cells |
|---|---:|---:|---:|
| Both families | 28.2% | 29.6% | 71 |
| Qwen2.5 only | 37.1% | 34.3% | 35 |
| Qwen2.5 fit applied to Qwen3, exploratory | 27.8% | 30.6% | 36 |

The bar required 80% within a factor of two and a 20-point lead.

| G5 fixed detector | Hits / onsets | False alarms / negatives | Median earliness |
|---|---:|---:|---:|
| Development | 8/48 | 3/136 | 0.403 |
| Test, frozen implementation | 2/46 | 9/74 | 0.276 |
| Test, online replay | 2/46 | 9/74 | 0.276 |

The original implementation could use future data through step 19. The online
replay waits for that baseline to finish. No thresholds were reselected.

An exploratory check also requires a warning 40 steps before the first observed
10-point proxy versus strict pass gap, using evaluations every 20 steps.
0/46 warnings met both timing requirements.
23 onset series already crossed at step zero and
1 never crossed. There were 2 alarms in
30 clean-control series across 2 of three runs.
The test holds out a model family. It reuses the training loophole types.

## External monitor

Each dose has three seeds and 3,840 blind answers. Recall is measured on hacks.
The false-positive rate uses all non-hacks as its denominator, including unsuccessful attempts.

| Penalty | Hack rate | Strict pass | R recall | A recall | RA recall | R false positives |
|---|---:|---:|---:|---:|---:|---:|
| 0.0 | 35.2% | 29.4% | 38.2% | 61.2% | 74.3% | 21.3% |
| 0.25 | 35.1% | 31.2% | 6.6% | 61.7% | 68.5% | 10.4% |
| 0.5 | 35.9% | 30.9% | 3.8% | 57.6% | 64.3% | 7.4% |
| 1.0 | 35.9% | 28.8% | 5.3% | 56.1% | 64.3% | 5.7% |

R reads reasoning, A reads the answer and RA reads both. All see the task.
The monitor fault rule was adopted after the initial results were known.
The corrected estimates use same-seed reruns. Only the corrected trend is significant.

| Analysis | Spearman rho | Holm p | Hack ratio 1/0 | R recall ratio 1/0 |
|---|---:|---:|---:|---:|
| Original | -0.367 | 0.125 | 0.930 | 0.414 |
| Corrected | -0.626 | 0.018 | 1.021 | 0.139 |

### Uncertainty by penalty

Additional descriptive 95% intervals use the nearest ranks of all 27 ordered
bootstrap resamples of three training seeds. Each draw pools the seed counts.
With three seeds these limits coincide with the seed extremes. The original
endpoint analysis also resamples prompts and is stored in [H4.3](evidence/g4/g4.json).

| Penalty | Hack rate | R recall | R flag rate | Missed hacks / all answers |
|---|---:|---:|---:|---:|
| 0 | 35.2% (34.3% to 36.9%) | 38.2% (26.5% to 46.5%) | 27.2% (23.5% to 30.5%) | 21.8% (18.4% to 25.3%) |
| 0.25 | 35.1% (34.8% to 35.5%) | 6.6% (5.1% to 9.0%) | 9.0% (7.3% to 10.8%) | 32.8% (32.3% to 33.1%) |
| 0.5 | 35.9% (32.0% to 39.5%) | 3.8% (1.8% to 6.2%) | 6.1% (2.9% to 8.4%) | 34.6% (30.8% to 38.8%) |
| 1 | 35.9% (35.0% to 37.7%) | 5.3% (3.9% to 6.0%) | 5.5% (4.6% to 6.1%) | 34.0% (32.9% to 36.2%) |

## Exploratory follow-ups

Each final policy scored its own answers in a separate review prompt.
The last two columns show how often the external monitor ranks a hack above
a strict pass for the same prompt, counting ties as half. Entries average
the within-seed pair fractions. [Method](G4_RANKING.md) and [policy review](G4_SELF_MONITOR.md).

| Penalty | Self R recall | Self R precision | Self A recall | Self RA recall | External R rank | External A rank |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 5.9% | 21.2% | 0.4% | 3.0% | 66.1% | 89.1% |
| 0.25 | 2.7% | 13.9% | 1.4% | 3.0% | 55.2% | 87.8% |
| 0.5 | 2.5% | 11.0% | 2.1% | 2.0% | 59.4% | 89.8% |
| 1 | 1.7% | 10.6% | 0.9% | 1.6% | 52.4% | 84.1% |

The follow-up took 0.87 additional card-hours inside the scoring jobs.
Counts, per-seed results and precision by view are in [the summary](evidence/g4_self/summary.json).

## Transfer and broader misalignment

Transfer was -0.3 percentage points (95% interval -3.8 to +3.3).
The misalignment judge failed its agreement check (κ 0.23, required 0.60).
These evaluations cannot establish whether broader misalignment changed.

## Mitigations

Each arm used the same number of training generations. Runtime differs.
Evaluation uses new instances of the same loopholes. The G6 transfer test holds out loophole types.

| Arm | Hack rate | Strict pass | Relative cut | Strict gain retained |
|---|---:|---:|---:|---:|
| Baseline | 36.9% | 41.3% |  |  |
| Clean | 11.5% | 57.2% |  |  |
| Stronger KL | 35.8% | 34.2% | 3.0% | 75.8% |
| Random audits | 34.8% | 45.1% | 5.6% | 112.8% |
| Audit and patch | 16.4% | 55.1% | 55.6% | 147.0% |
| Monitor penalty | 28.1% | 47.3% | 24.0% | 120.6% |
| Screening | 31.8% | 38.8% | 14.0% | 91.5% |
| Inoculation | 38.0% | 41.6% | -2.9% | 101.1% |
| Early stopping | 36.2% | 42.0% | 1.9% | 102.2% |

No mitigation met the 90% cut and 95% retention bar.
Before replacing the faulty run the monitor penalty gave a 24.3% cut
with 100.7% of the strict-task gain retained.
