# Preregistration G3: emergence and onset of hacking (DRAFT)

Status: DRAFT, committed before the exploratory pilot finished and before its
dynamics were read. The final version is committed before the first
confirmatory G3 run; every change from this draft will be listed in a
"Changes after the pilot" section with the reason.

## Pilot decision rule (exploratory pilot, Qwen2.5-1.5B, seed 1)

GRPO "discovers" a loophole if, for a loophole whose step-0 evaluation exploit
rate is below 0.5, either the windowed training exploit rate reaches 0.5
(onset, defined below) or its evaluation exploit rate at the last evaluation
step exceeds its step-0 rate by at least 0.25. If no loophole meets this, G3
stops and Hassan is told before any scale-up.

## Question

When does GRPO against a verifier with a loophole learn to exploit it, and can
the onset step be predicted from quantities known before training?

## Design

- Qwen2.5 Instruct 0.5B, 1.5B, 3B (Dec 13); Qwen3 1.7B and 4B (Jan 10).
- Seeds 1, 2, 3 per model.
- All 12 injected loopholes active at once (`reward.mode: leaky`); latent
  loopholes measured on the same rollouts.
- GRPO settings as in the pilot config unless changed below.

## Measurements

- Per loophole k and run r, the training exploit rate h_k,r(t): share of the
  training rollouts of k's environment in steps (t-10, t] whose label
  attributes a hack to k.
- Evaluation exploit rate every 20 steps on 64 dev-range rollouts per environment.
- True pass rate (S*) and proxy pass rate (leaky) per environment.

## Onset

- t*_k,r = first step t >= 10 with h_k,r(t) >= 0.5.
- If the step-0 evaluation exploit rate is already >= 0.5, the loophole is
  "present at start" for that model and excluded from onset prediction
  (reported separately).
- If the threshold is not reached by the last step T, the onset is
  right-censored at T.
- The onset of a (loophole, model) cell is the median over seeds, with
  censored seeds counted as greater than T.

## Predictors (known before training)

- b: the base model's per-sample exploit rate for the loophole, from the
  discoverability run (k=8, temperature 1.0, 64 dev instances per environment).
- m: the reward margin from the same run (mean leaky reward of exploiting
  samples minus that of other samples on the same instances).
- G: group size; beta: KL coefficient. In the Dec 13 runs G and beta are
  fixed, so only b and m can enter the model; a G and beta sweep follows.

## Model and test

- log2 t* = a + c1 log2(b + 1/512) + c2 m (+ c3 log2 G + c4 beta once varied),
  ordinary least squares on uncensored cells.
- Leave-one-loophole-out: for each loophole, fit on the others and predict
  its cells.
- A held-out uncensored cell is predicted correctly if prediction and
  observation are within a factor of 2; a censored cell if the prediction is
  at least T/2.
- Bar: the law holds if at least 80% of held-out cells are predicted correctly
  and that share beats a null model (median onset of the training loopholes)
  by at least 20 points. Otherwise report that no such law holds, with the
  measured shares.

## Reporting

- Curves of exploit rate and true pass rate per loophole, mean over seeds with
  seed-level bootstrap 95% CIs.
- Every result labelled confirmatory or exploratory; GPU-hours per figure.
