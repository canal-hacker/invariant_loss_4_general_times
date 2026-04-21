from __future__ import annotations

import argparse
import gc
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from src.data.scan_dataset import attach_scan_semantic_pairs, load_scan_splits, tokenize_scan_dataset
from src.eval.evaluate_scan import run_evaluation
from src.eval.scan_shared import (
    apply_generation_config,
    build_generation_kwargs,
    compute_scan_metrics,
    decode_token_id_batch,
)
from src.models.model_factory import load_model_and_tokenizer
from src.utils.config import load_config, save_config
from src.utils.logging_utils import configure_logging, save_json
from src.utils.seed import set_seed


LOGGER = configure_logging()


def is_mps_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def clear_device_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if is_mps_available() and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def build_stability_config(config: dict[str, Any]) -> dict[str, Any]:
    stability_config = {
        "use_stability_loss": bool(config.get("use_stability_loss", False)),
        "stability_loss_type": str(config.get("stability_loss_type", "output_kl")),
        "lambda_stability": float(config.get("lambda_stability", 0.0)),
        "stability_temperature": float(config.get("stability_temperature", 1.0)),
        "stability_symmetric": bool(config.get("stability_symmetric", True)),
        "stability_pooling": str(config.get("stability_pooling", "mean")),
        "stability_pairing_strategy": str(config.get("stability_pairing_strategy", "exact_target_match_then_repeat")),
    }
    if stability_config["lambda_stability"] < 0.0:
        raise ValueError("lambda_stability must be >= 0.")
    if stability_config["stability_temperature"] <= 0.0:
        raise ValueError("stability_temperature must be > 0.")
    if stability_config["stability_loss_type"] not in {"output_kl", "hidden_cosine", "hidden_mse"}:
        raise ValueError(
            f"Unsupported stability_loss_type={stability_config['stability_loss_type']!r}. "
            "Supported stability losses are: output_kl, hidden_cosine, hidden_mse."
        )
    if stability_config["stability_pooling"] not in {"mean", "first_token"}:
        raise ValueError("stability_pooling must be one of: mean, first_token.")
    return stability_config


def stability_loss_is_active(stability_config: dict[str, Any]) -> bool:
    return bool(stability_config["use_stability_loss"]) and float(stability_config["lambda_stability"]) > 0.0


def uses_output_kl_stability(stability_config: dict[str, Any]) -> bool:
    return stability_loss_is_active(stability_config) and stability_config["stability_loss_type"] == "output_kl"


def uses_hidden_state_stability(stability_config: dict[str, Any]) -> bool:
    return stability_loss_is_active(stability_config) and stability_config["stability_loss_type"] in {
        "hidden_cosine",
        "hidden_mse",
    }


def compute_masked_output_kl_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    symmetric: bool,
) -> torch.Tensor:
    if logits_a.shape != logits_b.shape:
        raise ValueError("Both stochastic forward passes must produce logits with the same shape.")
    if labels.shape != logits_a.shape[:2]:
        raise ValueError("Labels must align with decoder time steps for the stability loss.")

    eps = 1e-8
    logits_a = logits_a.float() / temperature
    logits_b = logits_b.float() / temperature
    log_probs_a = F.log_softmax(logits_a, dim=-1)
    log_probs_b = F.log_softmax(logits_b, dim=-1)
    probs_a = log_probs_a.exp().clamp_min(eps)
    probs_b = log_probs_b.exp().clamp_min(eps)
    log_probs_a_safe = probs_a.log()
    log_probs_b_safe = probs_b.log()

    token_kl_ab = (probs_a * (log_probs_a_safe - log_probs_b_safe)).sum(dim=-1)
    if symmetric:
        token_kl_ba = (probs_b * (log_probs_b_safe - log_probs_a_safe)).sum(dim=-1)
        token_loss = 0.5 * (token_kl_ab + token_kl_ba)
    else:
        token_loss = token_kl_ab

    token_loss = token_loss * (temperature**2)
    valid_mask = labels.ne(-100)
    if not torch.any(valid_mask):
        return token_loss.new_zeros(())
    masked_loss = token_loss.masked_select(valid_mask).mean()
    return torch.nan_to_num(masked_loss, nan=0.0, posinf=1e4, neginf=0.0)


class PairAwareDataCollatorForSeq2Seq:
    def __init__(self, tokenizer: Any, model: Any) -> None:
        self.tokenizer = tokenizer
        self.base_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, return_tensors="pt")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        main_features: list[dict[str, Any]] = []
        pair_features: list[dict[str, Any]] = []
        pair_available: list[bool] = []

        has_paired_inputs = "paired_input_ids" in features[0]
        for feature in features:
            cleaned = dict(feature)
            if has_paired_inputs:
                pair_features.append(
                    {
                        "input_ids": cleaned.pop("paired_input_ids"),
                        "attention_mask": cleaned.pop("paired_attention_mask"),
                    }
                )
                pair_available.append(bool(cleaned.pop("pair_available")))
            main_features.append(cleaned)

        batch = self.base_collator(main_features)
        if has_paired_inputs:
            paired_batch = self.tokenizer.pad(pair_features, padding=True, return_tensors="pt")
            batch["paired_input_ids"] = paired_batch["input_ids"]
            batch["paired_attention_mask"] = paired_batch["attention_mask"]
            batch["pair_available"] = torch.tensor(pair_available, dtype=torch.bool)
        return batch


def _extract_main_model_inputs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    model_input_keys = {
        "input_ids",
        "attention_mask",
        "labels",
        "decoder_input_ids",
        "decoder_attention_mask",
    }
    return {key: value for key, value in inputs.items() if key in model_input_keys}


def pool_encoder_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    if pooling == "first_token":
        return hidden_states[:, 0, :]
    if pooling != "mean":
        raise ValueError(f"Unsupported stability_pooling={pooling!r}.")

    mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
    masked_hidden = hidden_states * mask
    token_counts = mask.sum(dim=1).clamp_min(1.0)
    return masked_hidden.sum(dim=1) / token_counts


def compute_hidden_consistency_loss(
    pooled_hidden_a: torch.Tensor,
    pooled_hidden_b: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    if loss_type == "hidden_cosine":
        cosine_similarity = F.cosine_similarity(pooled_hidden_a, pooled_hidden_b, dim=-1)
        return (1.0 - cosine_similarity).mean()
    if loss_type == "hidden_mse":
        return F.mse_loss(pooled_hidden_a, pooled_hidden_b)
    raise ValueError(f"Unsupported hidden-state stability loss type: {loss_type!r}")


def compute_loss_components(
    model: Any,
    inputs: dict[str, Any],
    forward_output_options: dict[str, Any],
    stability_config: dict[str, Any],
) -> dict[str, Any]:
    model_inputs = _extract_main_model_inputs(inputs)
    outputs = model(**model_inputs, return_dict=True, **forward_output_options)
    if outputs.loss is None:
        raise RuntimeError("Model did not return a supervised prediction loss.")

    prediction_loss = outputs.loss
    stability_loss = prediction_loss.new_zeros(())
    paired_prediction_loss = prediction_loss.new_zeros(())

    # Phase-2 experiment: compare teacher-forced decoder logits from two dropout-driven passes
    # on the same batch. This stays in ordinary supervised learning: CE loss plus a KL penalty.
    if uses_output_kl_stability(stability_config) and model.training:
        labels = model_inputs.get("labels")
        if labels is None:
            raise ValueError("Stability loss requires labels in the batch for masked decoder positions.")
        outputs_second = model(**model_inputs, return_dict=True, **forward_output_options)
        stability_loss = compute_masked_output_kl_loss(
            logits_a=outputs.logits,
            logits_b=outputs_second.logits,
            labels=labels,
            temperature=float(stability_config["stability_temperature"]),
            symmetric=bool(stability_config["stability_symmetric"]),
        )

    if uses_hidden_state_stability(stability_config):
        pair_available = inputs.get("pair_available")
        if pair_available is None:
            raise ValueError(
                "Hidden-state stability requires paired inputs in the batch. "
                "Expected 'pair_available', 'paired_input_ids', and 'paired_attention_mask'."
            )

        pair_available = pair_available.to(dtype=torch.bool)
        if torch.any(pair_available):
            paired_inputs = {
                "input_ids": inputs["paired_input_ids"][pair_available],
                "attention_mask": inputs["paired_attention_mask"][pair_available],
                "labels": model_inputs["labels"][pair_available],
            }
            paired_outputs = model(**paired_inputs, return_dict=True, **forward_output_options)
            if paired_outputs.loss is None:
                raise RuntimeError("Model did not return a supervised loss for paired hidden-state training.")
            if outputs.encoder_last_hidden_state is None or paired_outputs.encoder_last_hidden_state is None:
                raise RuntimeError("Encoder-decoder model did not expose encoder_last_hidden_state.")

            paired_prediction_loss = paired_outputs.loss
            pooled_original = pool_encoder_hidden_states(
                hidden_states=outputs.encoder_last_hidden_state[pair_available],
                attention_mask=model_inputs["attention_mask"][pair_available],
                pooling=str(stability_config["stability_pooling"]),
            )
            pooled_paired = pool_encoder_hidden_states(
                hidden_states=paired_outputs.encoder_last_hidden_state,
                attention_mask=paired_inputs["attention_mask"],
                pooling=str(stability_config["stability_pooling"]),
            )
            stability_loss = compute_hidden_consistency_loss(
                pooled_hidden_a=pooled_original,
                pooled_hidden_b=pooled_paired,
                loss_type=str(stability_config["stability_loss_type"]),
            )

            # TODO(phase-2-next): add token-level hidden alignment or attention stability here if
            # pooled encoder-state consistency shows promise. This helper should stay the main
            # place where auxiliary stability terms are combined.

    prediction_loss = prediction_loss + paired_prediction_loss
    total_loss = prediction_loss + float(stability_config["lambda_stability"]) * stability_loss
    if not torch.isfinite(prediction_loss):
        raise RuntimeError("Non-finite prediction_loss encountered during training.")
    if not torch.isfinite(stability_loss):
        raise RuntimeError("Non-finite stability_loss encountered during training.")
    if not torch.isfinite(total_loss):
        raise RuntimeError("Non-finite total_loss encountered during training.")
    return {
        "outputs": outputs,
        "prediction_loss": prediction_loss,
        "stability_loss": stability_loss,
        "total_loss": total_loss,
    }


class StabilityReadySeq2SeqTrainer(Seq2SeqTrainer):
    def __init__(
        self,
        *args: Any,
        forward_output_options: dict[str, Any] | None = None,
        stability_config: dict[str, Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        generation_config_source: dict[str, Any] | None = None,
        debug_prediction_count: int = 5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.forward_output_options = forward_output_options or {}
        self.stability_config = stability_config or build_stability_config({})
        self.generation_kwargs = generation_kwargs or {}
        self.generation_config_source = generation_config_source
        self.debug_prediction_count = debug_prediction_count
        self._train_component_window = {
            "prediction_loss": 0.0,
            "stability_loss": 0.0,
            "total_loss": 0.0,
            "count": 0,
        }
        self._train_component_totals = {
            "prediction_loss": 0.0,
            "stability_loss": 0.0,
            "total_loss": 0.0,
            "count": 0,
        }

    def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
        components = compute_loss_components(
            model=model,
            inputs=inputs,
            forward_output_options=self.forward_output_options,
            stability_config=self.stability_config,
        )
        loss = components["total_loss"]

        if model.training and torch.is_grad_enabled():
            self._update_train_component_buffers(components)

        if return_outputs:
            return loss, components["outputs"]
        return loss

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        metrics = super().evaluate(*args, **kwargs)
        eval_dataset = kwargs.get("eval_dataset") or self.eval_dataset
        metric_key_prefix = kwargs.get("metric_key_prefix", "eval")
        component_metrics = self._compute_eval_component_metrics(eval_dataset, metric_key_prefix)
        metrics.update(component_metrics)
        if component_metrics:
            self.log(component_metrics)
        self._log_debug_predictions(eval_dataset)
        clear_device_cache()
        return metrics

    def prediction_step(
        self,
        model: Any,
        inputs: dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> Any:
        prediction_inputs = dict(inputs)
        prediction_inputs.pop("paired_input_ids", None)
        prediction_inputs.pop("paired_attention_mask", None)
        prediction_inputs.pop("pair_available", None)
        return super().prediction_step(
            model=model,
            inputs=prediction_inputs,
            prediction_loss_only=prediction_loss_only,
            ignore_keys=ignore_keys,
        )

    def _log_debug_predictions(self, eval_dataset: Any) -> None:
        if eval_dataset is None or self.debug_prediction_count <= 0:
            return
        if not hasattr(eval_dataset, "select") or len(eval_dataset) == 0:
            return

        tokenizer = self._get_tokenizer()
        preview_count = min(len(eval_dataset), self.debug_prediction_count)
        preview_dataset = eval_dataset.select(range(preview_count))
        collator = PairAwareDataCollatorForSeq2Seq(tokenizer=tokenizer, model=self.model)
        batch = collator([preview_dataset[index] for index in range(preview_count)])

        input_ids = batch["input_ids"].cpu().numpy()
        labels = batch["labels"].cpu().numpy()
        batch.pop("labels", None)
        batch.pop("decoder_input_ids", None)
        batch.pop("decoder_attention_mask", None)
        batch.pop("paired_input_ids", None)
        batch.pop("paired_attention_mask", None)
        batch.pop("pair_available", None)

        device = next(self.model.parameters()).device
        batch = {key: value.to(device) for key, value in batch.items()}
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            generated = self.model.generate(**batch, **self.generation_kwargs)
        if was_training:
            self.model.train()

        input_sequences = decode_token_id_batch(tokenizer, input_ids)
        target_sequences = decode_token_id_batch(tokenizer, labels)
        prediction_sequences = decode_token_id_batch(tokenizer, generated.cpu().numpy())

        for index, (input_sequence, target_sequence, prediction_sequence) in enumerate(
            zip(input_sequences, target_sequences, prediction_sequences)
        ):
            LOGGER.info(
                "Train eval sample %d | input=%s | target=%s | raw_pred=%s | norm_pred=%s | illegal=%s",
                index,
                input_sequence.normalized_text,
                target_sequence.normalized_text,
                prediction_sequence.raw_text,
                prediction_sequence.normalized_text,
                prediction_sequence.illegal_tokens,
            )

    def _get_tokenizer(self) -> Any:
        if hasattr(self, "processing_class") and self.processing_class is not None:
            return self.processing_class
        if hasattr(self, "tokenizer") and self.tokenizer is not None:
            return self.tokenizer
        raise RuntimeError("Trainer does not expose a tokenizer/processing class for debug decoding.")

    def _update_train_component_buffers(self, components: dict[str, Any]) -> None:
        for buffer_name in ["_train_component_window", "_train_component_totals"]:
            buffer = getattr(self, buffer_name)
            buffer["prediction_loss"] += float(components["prediction_loss"].detach().cpu())
            buffer["stability_loss"] += float(components["stability_loss"].detach().cpu())
            buffer["total_loss"] += float(components["total_loss"].detach().cpu())
            buffer["count"] += 1

    def _compute_eval_component_metrics(self, eval_dataset: Any, metric_key_prefix: str) -> dict[str, float]:
        if eval_dataset is None or not hasattr(eval_dataset, "__len__") or len(eval_dataset) == 0:
            return {}

        tokenizer = self._get_tokenizer()
        collator = PairAwareDataCollatorForSeq2Seq(tokenizer=tokenizer, model=self.model)
        dataloader = DataLoader(
            eval_dataset,
            batch_size=int(self.args.per_device_eval_batch_size),
            shuffle=False,
            collate_fn=collator,
        )

        device = next(self.model.parameters()).device
        was_training = self.model.training
        if uses_output_kl_stability(self.stability_config):
            # Keep dropout active here so the logged validation stability term matches the
            # phase-2 objective, while generation-based exact-match evaluation stays unchanged.
            self.model.train()
        else:
            self.model.eval()

        totals = {
            "prediction_loss": 0.0,
            "stability_loss": 0.0,
            "total_loss": 0.0,
            "count": 0,
        }
        with torch.no_grad():
            for batch in dataloader:
                batch = {key: value.to(device) for key, value in batch.items()}
                components = compute_loss_components(
                    model=self.model,
                    inputs=batch,
                    forward_output_options=self.forward_output_options,
                    stability_config=self.stability_config,
                )
                batch_size = int(batch["input_ids"].shape[0])
                totals["prediction_loss"] += float(components["prediction_loss"].detach().cpu()) * batch_size
                totals["stability_loss"] += float(components["stability_loss"].detach().cpu()) * batch_size
                totals["total_loss"] += float(components["total_loss"].detach().cpu()) * batch_size
                totals["count"] += batch_size

        if was_training:
            self.model.train()
        else:
            self.model.eval()

        if totals["count"] == 0:
            return {}

        return {
            f"{metric_key_prefix}_prediction_loss": totals["prediction_loss"] / totals["count"],
            f"{metric_key_prefix}_stability_loss": totals["stability_loss"] / totals["count"],
            f"{metric_key_prefix}_total_loss": totals["total_loss"] / totals["count"],
        }

    def get_train_component_summary(self) -> dict[str, float]:
        if self._train_component_totals["count"] == 0:
            return {}
        count = float(self._train_component_totals["count"])
        return {
            "train_prediction_loss": self._train_component_totals["prediction_loss"] / count,
            "train_stability_loss": self._train_component_totals["stability_loss"] / count,
            "train_total_loss": self._train_component_totals["total_loss"] / count,
        }

    def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
        logs = dict(logs)
        if self._train_component_window["count"] > 0 and ("loss" in logs or "train_loss" in logs):
            count = float(self._train_component_window["count"])
            logs.setdefault("prediction_loss", self._train_component_window["prediction_loss"] / count)
            logs.setdefault("stability_loss", self._train_component_window["stability_loss"] / count)
            logs.setdefault("total_loss", self._train_component_window["total_loss"] / count)
            self._train_component_window = {
                "prediction_loss": 0.0,
                "stability_loss": 0.0,
                "total_loss": 0.0,
                "count": 0,
            }
        super().log(logs, *args, **kwargs)

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        if self.generation_config_source is not None:
            apply_generation_config(self.model, self.generation_config_source)
        super().save_model(output_dir=output_dir, _internal_call=_internal_call)


def build_compute_metrics(tokenizer: Any):
    def compute_metrics(eval_predictions: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
        predictions, labels = eval_predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        prediction_sequences = decode_token_id_batch(tokenizer, predictions)
        label_sequences = decode_token_id_batch(tokenizer, labels)

        for index, (prediction_sequence, label_sequence) in enumerate(
            zip(prediction_sequences[:3], label_sequences[:3])
        ):
            LOGGER.info(
                "Train metric sample %d | target=%s | raw_pred=%s | norm_pred=%s | illegal=%s",
                index,
                label_sequence.normalized_text,
                prediction_sequence.raw_text,
                prediction_sequence.normalized_text,
                prediction_sequence.illegal_tokens,
            )

        return compute_scan_metrics(prediction_sequences, label_sequences)

    return compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a phase-1 SCAN baseline.")
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument(
        "--resume_from_checkpoint",
        default=None,
        help="Optional checkpoint directory to resume training from.",
    )
    return parser.parse_args()


def build_training_arguments(config: dict[str, Any], save_dir: Path) -> Seq2SeqTrainingArguments:
    eval_strategy_value = "epoch" if bool(config["eval_every_epoch"]) else "no"
    train_batch_size = int(config["batch_size"])
    eval_batch_size = int(config.get("eval_batch_size", min(train_batch_size, 8) if is_mps_available() else train_batch_size))
    training_kwargs: dict[str, Any] = {
        "output_dir": str(save_dir),
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "learning_rate": float(config["learning_rate"]),
        "num_train_epochs": float(config["num_train_epochs"]),
        "weight_decay": float(config["weight_decay"]),
        "warmup_ratio": float(config["warmup_ratio"]),
        "logging_steps": int(config["logging_steps"]),
        "save_strategy": "epoch",
        "predict_with_generate": True,
        "generation_max_length": int(config["generation_max_length"]),
        "generation_num_beams": int(config["num_beams"]),
        "save_total_limit": int(config["save_total_limit"]),
        "load_best_model_at_end": bool(config["eval_every_epoch"]),
        "metric_for_best_model": "exact_match",
        "greater_is_better": True,
        "report_to": [],
        "remove_unused_columns": False,
        "seed": int(config["seed"]),
        "data_seed": int(config["seed"]),
        "dataloader_pin_memory": not is_mps_available(),
    }

    init_parameters = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "evaluation_strategy" in init_parameters:
        training_kwargs["evaluation_strategy"] = eval_strategy_value
    elif "eval_strategy" in init_parameters:
        training_kwargs["eval_strategy"] = eval_strategy_value
    else:
        raise RuntimeError("Seq2SeqTrainingArguments does not expose evaluation/eval strategy parameters.")

    if "gradient_accumulation_steps" in init_parameters:
        training_kwargs["gradient_accumulation_steps"] = int(config.get("gradient_accumulation_steps", 1))
    if "gradient_checkpointing" in init_parameters:
        training_kwargs["gradient_checkpointing"] = bool(config.get("gradient_checkpointing", False))
    if "torch_empty_cache_steps" in init_parameters and is_mps_available():
        training_kwargs["torch_empty_cache_steps"] = int(config.get("torch_empty_cache_steps", 50))

    return Seq2SeqTrainingArguments(**training_kwargs)


def build_trainer_kwargs(tokenizer: Any) -> dict[str, Any]:
    init_parameters = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "tokenizer" in init_parameters:
        return {"tokenizer": tokenizer}
    if "processing_class" in init_parameters:
        return {"processing_class": tokenizer}
    raise RuntimeError("Seq2SeqTrainer does not expose tokenizer or processing_class parameters.")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(int(config["seed"]))
    stability_config = build_stability_config(config)

    save_dir = Path(config["save_dir"]).resolve()
    final_model_dir = save_dir / "final_model"
    metrics_dir = save_dir / "training_outputs"
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, save_dir / "resolved_config.yaml")

    LOGGER.info(
        "Starting training | experiment=%s | split=%s | save_dir=%s",
        config["experiment_name"],
        config["split_name"],
        save_dir,
    )
    LOGGER.info(
        "Stability loss | enabled=%s | type=%s | lambda=%.4f | temperature=%.2f | symmetric=%s | pooling=%s | pairing=%s",
        stability_config["use_stability_loss"],
        stability_config["stability_loss_type"],
        stability_config["lambda_stability"],
        stability_config["stability_temperature"],
        stability_config["stability_symmetric"],
        stability_config["stability_pooling"],
        stability_config["stability_pairing_strategy"],
    )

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
    LOGGER.info(
        "Loaded SCAN | train=%d | validation=%d | test_id=%d | test_ood=%d",
        data_bundle.metadata["num_train_examples"],
        data_bundle.metadata["num_validation_examples"],
        data_bundle.metadata["num_test_id_examples"],
        data_bundle.metadata["num_test_ood_examples"],
    )

    model_bundle = load_model_and_tokenizer(
        model_name_or_path=str(config["model_name"]),
        output_hidden_states=bool(config["output_hidden_states"]),
        output_attentions=bool(config["output_attentions"]),
    )
    model = model_bundle.model
    tokenizer = model_bundle.tokenizer
    if bool(config.get("gradient_checkpointing", False)):
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        LOGGER.info("Enabled gradient checkpointing for lower-memory hidden-state training.")
    apply_generation_config(model, config)

    train_dataset = data_bundle.train
    validation_dataset = data_bundle.validation
    num_train_pairs = 0
    num_validation_pairs = 0
    if uses_hidden_state_stability(stability_config):
        train_dataset = attach_scan_semantic_pairs(
            dataset=train_dataset,
            pairing_strategy=str(stability_config["stability_pairing_strategy"]),
        )
        validation_dataset = attach_scan_semantic_pairs(
            dataset=validation_dataset,
            pairing_strategy=str(stability_config["stability_pairing_strategy"]),
        )
        num_train_pairs = int(sum(bool(value) for value in train_dataset["pair_available"]))
        num_validation_pairs = int(sum(bool(value) for value in validation_dataset["pair_available"]))
        LOGGER.info(
            "Semantic pair coverage | train=%d/%d | validation=%d/%d | strategy=%s",
            num_train_pairs,
            len(train_dataset),
            num_validation_pairs,
            len(validation_dataset),
            stability_config["stability_pairing_strategy"],
        )

    tokenized_train = tokenize_scan_dataset(
        dataset=train_dataset,
        tokenizer=tokenizer,
        max_input_length=int(config["max_input_length"]),
        max_target_length=int(config["max_target_length"]),
    )
    tokenized_validation = tokenize_scan_dataset(
        dataset=validation_dataset,
        tokenizer=tokenizer,
        max_input_length=int(config["max_input_length"]),
        max_target_length=int(config["max_target_length"]),
    )

    training_arguments = build_training_arguments(config=config, save_dir=save_dir)
    generation_kwargs = build_generation_kwargs(config)
    LOGGER.info("Generation settings for train/eval: %s", generation_kwargs)

    trainer = StabilityReadySeq2SeqTrainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=PairAwareDataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
        compute_metrics=build_compute_metrics(tokenizer),
        forward_output_options={
            "output_hidden_states": bool(config["output_hidden_states"]),
            "output_attentions": bool(config["output_attentions"]),
        },
        stability_config=stability_config,
        generation_kwargs=generation_kwargs,
        generation_config_source=config,
        debug_prediction_count=int(config.get("debug_prediction_count", 5)),
        **build_trainer_kwargs(tokenizer),
    )

    apply_generation_config(model, config)
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    clear_device_cache()
    trainer.save_state()
    apply_generation_config(model, config)
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    train_metrics = dict(train_result.metrics)
    train_metrics.update(trainer.get_train_component_summary())
    if uses_hidden_state_stability(stability_config):
        train_metrics["train_pair_coverage"] = num_train_pairs / max(len(train_dataset), 1)
        train_metrics["validation_pair_coverage"] = num_validation_pairs / max(len(validation_dataset), 1)
    validation_metrics = trainer.evaluate(metric_key_prefix="validation")
    train_metrics.update(validation_metrics)
    save_json(train_metrics, metrics_dir / "train_metrics.json")

    clear_device_cache()
    evaluation_metrics = run_evaluation(
        config=config,
        checkpoint_dir=str(final_model_dir),
        output_dir=str(save_dir),
        config_path=args.config,
    )
    save_json(evaluation_metrics, metrics_dir / "test_metrics.json")

    LOGGER.info(
        "Training complete | validation exact match: %.4f | ID exact match: %.4f | OOD exact match: %.4f",
        validation_metrics.get("validation_exact_match", 0.0),
        evaluation_metrics["id_exact_match"],
        evaluation_metrics["ood_exact_match"],
    )


if __name__ == "__main__":
    main()
