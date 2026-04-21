# Compositional Generalisation in Tiny Language Models

This repo is a small research starter for measuring how a tiny transformer behaves on SCAN before and after simple stability-regularised fine-tuning losses.

The baseline pipeline does three things:

1. loads SCAN from Hugging Face `datasets`
2. trains a lightweight seq2seq baseline
3. evaluates both ID and OOD performance in a clean, reproducible way

## What ID and OOD Mean Here

In this project:

- `ID` means a held-out slice of the SCAN training split, so it stays close to the train-like distribution.
- `OOD` means the benchmark's held-out compositional split, such as SCAN `length`, where the test set is deliberately different from training.

The reported `ood_gap_vs_id` is:

`ID exact-match accuracy - OOD exact-match accuracy`

So a larger positive gap means compositional generalisation is worse than train-like generalisation.

## SCAN Setup

SCAN is a synthetic sequence-to-sequence benchmark where the model maps text commands to action sequences. This repo uses a direct text-to-text formulation:

- input: SCAN command string
- target: SCAN action string

The default baseline uses `google-t5/t5-small`: it is still lightweight enough for local experiments, has stable standard Hugging Face seq2seq support, and keeps hidden-state / attention access straightforward for later stability losses.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python -m src.train.train_baseline --config configs/baseline.yaml
```

This saves the trained model, tokenizer, metrics, and test predictions under the configured `save_dir`.

For a quick sanity-check run with a much smaller subset:

```bash
python -m src.train.train_baseline --config configs/quick_debug.yaml
```

For the first phase-2 experiment with output stability regularisation:

```bash
python -m src.train.train_baseline --config configs/stability_output.yaml
```

For the next phase-2 experiment with hidden-state consistency across equivalent SCAN commands:

```bash
python -m src.train.train_baseline --config configs/stability_hidden_cosine.yaml
```

## Output Stability Loss

The first phase-2 experiment keeps ordinary supervised seq2seq training and adds a small auxiliary regularizer:

`total_loss = prediction_loss + lambda_stability * stability_loss`

`prediction_loss` is the usual teacher-forced seq2seq cross-entropy. `stability_loss` is a masked KL penalty between decoder logits from two stochastic forward passes on the same batch, where stochasticity comes from dropout. This is still supervised learning, not RL: there are no rewards, policies, rollouts, or PPO-style updates.

The main stability config options are:

- `use_stability_loss`
- `stability_loss_type`
- `lambda_stability`
- `stability_temperature`
- `stability_symmetric`

## Hidden-State Stability

The hidden-state experiment is a more principled next step than output-KL alone. Instead of only matching output distributions under dropout noise, it encourages the encoder to map meaning-preserving command variants to a shared latent representation.

The current implementation uses:

- paired SCAN commands `x` and `x'` that have the same target sequence
- standard seq2seq cross-entropy on both `(x, y)` and `(x', y)`
- a pooled encoder-state consistency penalty between `x` and `x'`

By default, pairs are built conservatively:

- first retrieve a different command in the same split with the exact same SCAN target sequence
- then fall back to a safe repetition rewrite for simple `twice` / `thrice` cases

The main hidden-state config options are:

- `stability_loss_type: hidden_cosine` or `hidden_mse`
- `stability_pooling: mean` or `first_token`
- `stability_pairing_strategy`
- `lambda_stability`

This is still supervised learning, not RL. The model is optimized with cross-entropy plus an auxiliary representation-alignment term.

## Evaluate

To evaluate the saved final checkpoint:

```bash
python -m src.eval.evaluate_scan --config configs/baseline.yaml
```

For the quick debug run:

```bash
python -m src.eval.evaluate_scan --config configs/quick_debug.yaml
```

To evaluate a different checkpoint directory:

```bash
python -m src.eval.evaluate_scan --config configs/baseline.yaml --checkpoint_dir outputs/scan_length_t5_small/final_model
```

Or with the small wrapper script:

```bash
bash scripts/eval_checkpoint.sh configs/baseline.yaml outputs/scan_length_t5_small/final_model outputs/scan_length_t5_small
```

This writes `metrics.json`, `predictions.csv`, `debug_predictions.txt`, `run_summary.md`, and plots into the chosen output directory. `debug_predictions.txt` saves 20 side-by-side examples per split.

## Files to Edit Later for Stability Losses

For output stability and hidden-state stability, the main implementation lives in `src/train/train_baseline.py`. If this works and you want to add stronger hidden-state or attention stability later, the main places to touch are:

- `src/models/model_factory.py`
- `src/data/scan_dataset.py`
- `src/train/train_baseline.py`
- `configs/stability_hidden_cosine.yaml`

That is where you can request hidden states / attentions and add auxiliary losses on top of the normal seq2seq loss.

## Saved Outputs

Each run writes outputs into its configured `save_dir`. For the quick debug config, that is `results/scan_length_quick_debug/`.

The main sanity-check files are:

- `metrics.json`
- `predictions.csv`
- `run_summary.md`
- `plots/accuracy_by_split.png`
- `plots/input_length_histogram.png`
- `plots/exact_match_vs_input_length.png`
- `plots/accuracy_by_pattern.png`
- `plots/failure_buckets.png`

`predictions.csv` is the easiest place to inspect individual predictions, and `run_summary.md` gives a short written snapshot of the run.
