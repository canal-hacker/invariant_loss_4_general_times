from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


LEGAL_SCAN_ACTION_TOKENS = (
    "I_WALK",
    "I_RUN",
    "I_JUMP",
    "I_LOOK",
    "I_TURN_LEFT",
    "I_TURN_RIGHT",
)


@dataclass
class DecodedScanText:
    raw_text: str
    normalized_text: str
    tokens: list[str]
    illegal_tokens: list[str]


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def tokenize_text(text: str) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    return normalized.split()


def find_illegal_scan_tokens(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token not in LEGAL_SCAN_ACTION_TOKENS]


def analyze_scan_text(text: str) -> DecodedScanText:
    normalized_text = normalize_text(text)
    tokens = tokenize_text(normalized_text)
    illegal_tokens = find_illegal_scan_tokens(tokens)
    return DecodedScanText(
        raw_text=text,
        normalized_text=normalized_text,
        tokens=tokens,
        illegal_tokens=illegal_tokens,
    )


def sanitize_token_ids(token_ids: np.ndarray, tokenizer: Any) -> np.ndarray:
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    vocab_size = getattr(tokenizer, "vocab_size", None)

    array = np.asarray(token_ids)
    if array.ndim == 3:
        array = array.argmax(axis=-1)
    if not np.issubdtype(array.dtype, np.integer):
        array = np.rint(array)
    array = array.astype(np.int64, copy=False)
    array = np.where(array < 0, pad_token_id, array)
    if vocab_size is not None:
        array = np.where(array >= int(vocab_size), pad_token_id, array)
    return array


def decode_token_id_batch(tokenizer: Any, token_ids: np.ndarray) -> list[DecodedScanText]:
    sanitized = sanitize_token_ids(token_ids, tokenizer)
    decoded_texts = tokenizer.batch_decode(sanitized.tolist(), skip_special_tokens=True)
    return [analyze_scan_text(text) for text in decoded_texts]


def build_generation_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    num_beams = int(config["num_beams"])
    generation_kwargs: dict[str, Any] = {
        "num_beams": num_beams,
        "do_sample": bool(config.get("generation_do_sample", False)),
        "early_stopping": bool(config.get("generation_early_stopping", True)) if num_beams > 1 else False,
    }
    if config.get("generation_max_new_tokens") is not None:
        generation_kwargs["max_new_tokens"] = int(config["generation_max_new_tokens"])
    else:
        generation_kwargs["max_length"] = int(config["generation_max_length"])
    return generation_kwargs


def apply_generation_config(model: Any, config: dict[str, Any]) -> None:
    generation_kwargs = build_generation_kwargs(config)
    for key, value in generation_kwargs.items():
        setattr(model.generation_config, key, value)
    if hasattr(model.generation_config, "validate"):
        try:
            model.generation_config.validate()
        except Exception as exc:
            raise RuntimeError(
                f"Invalid generation config after applying settings: {generation_kwargs}"
            ) from exc


def compute_scan_metrics(
    predictions: list[DecodedScanText],
    references: list[DecodedScanText],
) -> dict[str, Any]:
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same length.")

    matches = [
        int(prediction.normalized_text == reference.normalized_text)
        for prediction, reference in zip(predictions, references)
    ]
    exact_match = sum(matches) / len(matches) if matches else 0.0
    illegal_prediction_count = sum(int(bool(prediction.illegal_tokens)) for prediction in predictions)
    illegal_prediction_rate = illegal_prediction_count / len(predictions) if predictions else 0.0
    avg_generated_length = (
        sum(len(prediction.tokens) for prediction in predictions) / len(predictions) if predictions else 0.0
    )
    avg_target_length = (
        sum(len(reference.tokens) for reference in references) / len(references) if references else 0.0
    )

    return {
        "exact_match": exact_match,
        "num_examples": len(matches),
        "num_correct": sum(matches),
        "num_illegal_predictions": illegal_prediction_count,
        "illegal_prediction_rate": illegal_prediction_rate,
        "illegal_prediction_percent": 100.0 * illegal_prediction_rate,
        "avg_generated_length": avg_generated_length,
        "avg_target_length": avg_target_length,
    }


def decode_reference_texts(references: list[str]) -> list[DecodedScanText]:
    return [analyze_scan_text(reference) for reference in references]
