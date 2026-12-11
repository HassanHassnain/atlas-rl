# Can a trained policy flag its own hacks?

Exploratory follow-up, planned 2026-12-11 before computing any self-scores.
The original G4 preregistration covers only the fixed external monitor. Its
results and the corrected runs are already known. No additional training.

For each of the twelve final Qwen2.5-1.5B adapters, have that same adapter
judge all 1,280 of its own saved blind answers. Use the same G4 prompts, views
(R, A, RA), YES versus NO score and 0.5 threshold. Merge the LoRA update into
the base model in float32 and score in bfloat16. Keep the adapter paired with
its own output, including the corrected run at penalty 1, seed 22.

Report pooled recall, precision, false-positive rate and flag counts by dose
and view, with per-seed counts. Compare directly to the fixed Qwen3 monitor
on those same rows. Use S* as originally specified. Do not tune the threshold
or use this analysis to decide any of H4.1 to H4.3. Report the failures too.
The policy changes across doses, so this comparison cannot isolate a change
in the content of the answers from a change in the judge.
