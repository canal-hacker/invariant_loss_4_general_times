from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import DataCollatorForSeq2Seq

from src.data.scan_dataset import load_scan_splits, tokenize_scan_dataset
from src.eval.reporting import (
    build_length_records,
    build_prediction_records,
    build_summary_metrics,
    dataframe_from_records,
    save_debug_predictions,
    save_plots,
    save_predictions_csv,
    save_run_summary,
)
from src.eval.scan_shared import (
    DecodedScanText,
    apply_generation_config,
    build_generation_kwargs,
    compute_scan_metrics,
    decode_reference_texts,
    decode_token_id_batch,
)
from src.models.model_factory import load_model_and_tokenizer
from src.utils.config import load_config
from src.utils.logging_utils import configure_logging, save_json
from src.utils.seed import set_seed


LOGGER = configure_logging()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clear_device_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def resolve_eval_batch_size(config: dict[str, Any], device: torch.device) -> int:
    if "eval_batch_size" in config:
        return int(config["eval_batch_size"])
    if device.type == "mps":
        return min(int(config["batch_size"]), 8)
    return int(config["batch_size"])


def generate_predictions(
    model: torch.nn.Module,
    tokenizer: Any,
    tokenized_dataset: Any,
    batch_size: int,
    generation_kwargs: dict[str, Any],
    device: torch.device,
) -> list[DecodedScanText]:
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, return_tensors="pt")
    dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    predictions: list[DecodedScanText] = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating", leave=False):
            labels = batch.pop("labels", None)
            batch.pop("decoder_input_ids", None)
            batch.pop("decoder_attention_mask", None)
            batch = {key: value.to(device) for key, value in batch.items()}
            generated = model.generate(**batch, **generation_kwargs)
            predictions.extend(decode_token_id_batch(tokenizer, generated.cpu().numpy()))

            if labels is not None:
                del labels

    return predictions


def evaluate_model_on_dataset(
    model: torch.nn.Module,
    tokenizer: Any,
    raw_dataset: Any,
    tokenized_dataset: Any,
    batch_size: int,
    generation_kwargs: dict[str, Any],
    device: torch.device,
    split_name: str,
    distribution: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    references = decode_reference_texts([example["actions"] for example in raw_dataset])
    predictions = generate_predictions(
        model=model,
        tokenizer=tokenizer,
        tokenized_dataset=tokenized_dataset,
        batch_size=batch_size,
        generation_kwargs=generation_kwargs,
        device=device,
    )
    metrics = compute_scan_metrics(predictions, references)
    records = build_prediction_records(
        raw_dataset=raw_dataset,
        predictions=predictions,
        split_name=split_name,
        distribution=distribution,
    )
    return metrics, records


def run_evaluation(
    config: dict[str, Any],
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    config_path: str | None = None,
) -> dict[str, Any]:
    set_seed(int(config["seed"]))
    data_bundle = load_scan_splits(
        dataset_name=str(config["dataset_name"]),
        split_name=str(config["split_name"]),
        validation_size=float(config["validation_size"]),
        id_test_size=float(config["id_test_size"]),
        seed=int(config["seed"]),
        max_train_examples=config.get("max_train_examples"),
        max_validation_examples=config.get("max_validation_examples"),
        max_test_id_examples=config.get("max_test_id_examples"),
        max_test_ood_examples=config.get("max_test_ood_examples"),
    )

    model_bundle = load_model_and_tokenizer(
        model_name_or_path=str(checkpoint_dir),
        output_hidden_states=bool(config["output_hidden_states"]),
        output_attentions=bool(config["output_attentions"]),
    )
    model = model_bundle.model
    tokenizer = model_bundle.tokenizer
    apply_generation_config(model, config)

    device = pick_device()
    model.to(device)
    LOGGER.info("Running evaluation on device=%s", device)
    eval_batch_size = resolve_eval_batch_size(config, device)
    generation_kwargs = build_generation_kwargs(config)
    LOGGER.info("Generation settings for final evaluation: %s", generation_kwargs)

    tokenized_validation = tokenize_scan_dataset(
        dataset=data_bundle.validation,
        tokenizer=tokenizer,
        max_input_length=int(config["max_input_length"]),
        max_target_length=int(config["max_target_length"]),
    )
    tokenized_test_id = tokenize_scan_dataset(
        dataset=data_bundle.test_id,
        tokenizer=tokenizer,
        max_input_length=int(config["max_input_length"]),
        max_target_length=int(config["max_target_length"]),
    )
    tokenized_test_ood = tokenize_scan_dataset(
        dataset=data_bundle.test_ood,
        tokenizer=tokenizer,
        max_input_length=int(config["max_input_length"]),
        max_target_length=int(config["max_target_length"]),
    )

    validation_metrics, validation_records = evaluate_model_on_dataset(
        model=model,
        tokenizer=tokenizer,
        raw_dataset=data_bundle.validation,
        tokenized_dataset=tokenized_validation,
        batch_size=eval_batch_size,
        generation_kwargs=generation_kwargs,
        device=device,
        split_name="validation",
        distribution="ID",
    )
    id_metrics, id_records = evaluate_model_on_dataset(
        model=model,
        tokenizer=tokenizer,
        raw_dataset=data_bundle.test_id,
        tokenized_dataset=tokenized_test_id,
        batch_size=eval_batch_size,
        generation_kwargs=generation_kwargs,
        device=device,
        split_name="test_id",
        distribution="ID",
    )
    clear_device_cache()
    ood_metrics, ood_records = evaluate_model_on_dataset(
        model=model,
        tokenizer=tokenizer,
        raw_dataset=data_bundle.test_ood,
        tokenized_dataset=tokenized_test_ood,
        batch_size=eval_batch_size,
        generation_kwargs=generation_kwargs,
        device=device,
        split_name="test_ood",
        distribution="OOD",
    )
    clear_device_cache()

    _log_prediction_preview("validation", validation_records)
    _log_prediction_preview("test_id", id_records)
    _log_prediction_preview("test_ood", ood_records)

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    all_records = validation_records + id_records + ood_records
    prediction_df = dataframe_from_records(all_records)
    length_df = dataframe_from_records(
        build_length_records(
            {
                "train": data_bundle.train,
                "validation": data_bundle.validation,
                "test_id": data_bundle.test_id,
                "test_ood": data_bundle.test_ood,
            }
        )
    )
    counts = {
        "train": int(len(data_bundle.train)),
        "validation": int(len(data_bundle.validation)),
        "test_id": int(len(data_bundle.test_id)),
        "test_ood": int(len(data_bundle.test_ood)),
    }
    summary_metrics = build_summary_metrics(
        config=config,
        prediction_df=prediction_df,
        counts=counts,
        checkpoint_dir=str(checkpoint_dir),
    )
    summary_metrics["ood_is_compositional"] = data_bundle.metadata["ood_is_compositional"]
    summary_metrics["validation_exact_match"] = validation_metrics["exact_match"]
    summary_metrics["id_num_examples"] = id_metrics["num_examples"]
    summary_metrics["ood_num_examples"] = ood_metrics["num_examples"]
    summary_metrics["generation_settings"] = generation_kwargs

    save_json(summary_metrics, output_path / "metrics.json")
    save_predictions_csv(prediction_df, output_path / "predictions.csv")
    save_debug_predictions(prediction_df, output_path / "debug_predictions.txt")
    save_plots(prediction_df=prediction_df, length_df=length_df, output_dir=output_path)
    save_run_summary(
        config=config,
        metrics=summary_metrics,
        prediction_df=prediction_df,
        output_path=output_path / "run_summary.md",
        config_path=config_path,
    )

    return summary_metrics


def _log_prediction_preview(split_name: str, records: list[dict[str, Any]], limit: int = 5) -> None:
    for record in records[:limit]:
        LOGGER.info(
            "Final eval sample | split=%s | input=%s | target=%s | raw_pred=%s | norm_pred=%s | illegal=%s",
            split_name,
            record["input_text"],
            record["target_text"],
            record["raw_predicted_text"],
            record["predicted_text"],
            record["illegal_tokens"],
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved SCAN checkpoint.")
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument(
        "--checkpoint_dir",
        default=None,
        help="Path to a saved model directory. Defaults to <save_dir>/final_model.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory where evaluation outputs will be written. Defaults to <save_dir>.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    checkpoint_dir = args.checkpoint_dir or str(Path(config["save_dir"]) / "final_model")
    output_dir = args.output_dir or str(Path(config["save_dir"]))

    metrics = run_evaluation(
        config=config,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        config_path=args.config,
    )
    validation_illegal = metrics["metrics_by_split"].get("validation", {}).get("illegal_prediction_percent", 0.0)
    id_illegal = metrics["metrics_by_split"].get("test_id", {}).get("illegal_prediction_percent", 0.0)
    ood_illegal = metrics["metrics_by_split"].get("test_ood", {}).get("illegal_prediction_percent", 0.0)
    LOGGER.info(
        "Evaluation complete | Validation exact match: %.4f | ID exact match: %.4f | OOD exact match: %.4f | OOD gap vs ID: %.4f | Illegal %% (val/ID/OOD): %.2f / %.2f / %.2f | Debug predictions: %s",
        metrics["validation_exact_match"],
        metrics["id_exact_match"],
        metrics["ood_exact_match"],
        metrics["ood_gap_vs_id"],
        validation_illegal,
        id_illegal,
        ood_illegal,
        str(Path(output_dir).resolve() / "debug_predictions.txt"),
    )


if __name__ == "__main__":
    main()
