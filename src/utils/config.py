from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REQUIRED_CONFIG_KEYS = {
    "experiment_name",
    "output_dir",
    "seed",
    "dataset_name",
    "split_name",
    "model_name",
    "max_input_length",
    "max_target_length",
    "batch_size",
    "learning_rate",
    "num_train_epochs",
    "weight_decay",
    "warmup_ratio",
    "eval_every_epoch",
}


def load_config(config_path: str | Path) -> dict[str, Any]:
    config_file = Path(config_path).expanduser().resolve()
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping.")

    missing_keys = sorted(REQUIRED_CONFIG_KEYS - set(config.keys()))
    if missing_keys:
        missing = ", ".join(missing_keys)
        raise ValueError(f"Missing required config keys: {missing}")

    project_root = Path.cwd().resolve()
    output_dir = _resolve_project_path(config["output_dir"], project_root)
    save_dir_value = config.get("save_dir") or output_dir / config["experiment_name"]
    save_dir = _resolve_project_path(save_dir_value, project_root)

    validation_size = float(config.get("validation_size", 0.1))
    id_test_size = float(config.get("id_test_size", 0.1))
    if validation_size <= 0 or id_test_size <= 0:
        raise ValueError("validation_size and id_test_size must both be > 0.")
    if validation_size + id_test_size >= 1.0:
        raise ValueError("validation_size + id_test_size must be < 1.0.")

    config["output_dir"] = str(output_dir)
    config["save_dir"] = str(save_dir)
    config["validation_size"] = validation_size
    config["id_test_size"] = id_test_size
    config["num_beams"] = int(config.get("num_beams", 1))
    config["generation_max_length"] = int(config.get("generation_max_length", config["max_target_length"]))
    config["generation_max_new_tokens"] = (
        int(config["generation_max_new_tokens"]) if config.get("generation_max_new_tokens") is not None else None
    )
    config["generation_do_sample"] = bool(config.get("generation_do_sample", False))
    config["generation_early_stopping"] = (
        bool(config.get("generation_early_stopping", True)) if config["num_beams"] > 1 else False
    )
    config["use_stability_loss"] = bool(config.get("use_stability_loss", False))
    config["stability_loss_type"] = str(config.get("stability_loss_type", "output_kl"))
    config["lambda_stability"] = float(config.get("lambda_stability", 0.0))
    config["stability_temperature"] = float(config.get("stability_temperature", 1.0))
    config["stability_symmetric"] = bool(config.get("stability_symmetric", True))
    config["stability_pooling"] = str(config.get("stability_pooling", "mean"))
    config["stability_pairing_strategy"] = str(
        config.get("stability_pairing_strategy", "exact_target_match_then_repeat")
    )
    config["output_hidden_states"] = bool(config.get("output_hidden_states", False))
    config["output_attentions"] = bool(config.get("output_attentions", False))
    config["gradient_checkpointing"] = bool(config.get("gradient_checkpointing", False))
    config["logging_steps"] = int(config.get("logging_steps", 25))
    config["save_total_limit"] = int(config.get("save_total_limit", 2))
    config["debug_prediction_count"] = int(config.get("debug_prediction_count", 5))

    return config


def save_config(config: dict[str, Any], output_path: str | Path) -> None:
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def _resolve_project_path(path_value: str | Path, project_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()
