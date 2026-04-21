# Research Note

## Hypothesis

A tiny transformer with stability-regularised fine-tuning can recover a meaningful fraction of the OOD gap on compositional generalisation benchmarks.

## Why Start with SCAN

SCAN is a clean first benchmark because the task is small, fast to run, and explicitly designed to test compositional generalisation rather than broad open-ended language ability.

## What Phase 1 Does

Phase 1 only establishes a reproducible baseline:

- load a standard SCAN split
- train a small seq2seq model
- measure train-like ID accuracy and compositional OOD accuracy

## What Phase 2 Might Add

Phase 2 can keep the same supervised pipeline and add auxiliary stability losses during fine-tuning. A stronger next experiment is hidden-state consistency across meaning-preserving command pairs, for example equivalent SCAN commands that map to the same action sequence. The intuition is to encourage a shared latent representation for equivalent commands, not just similar output distributions under dropout noise. Later variants can extend this to richer hidden-state alignment or attention-level stability terms.
