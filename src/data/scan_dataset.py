from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizerBase


SCAN_DATA_URL = "https://raw.githubusercontent.com/brendenlake/SCAN/master/{directory}/tasks_{split}_{config}.txt"

COMMON_SCAN_SPLITS = (
    "simple",
    "length",
    "addprim_jump",
    "addprim_turn_left",
    "filler_num0",
    "filler_num1",
    "filler_num2",
    "filler_num3",
    "template_around_right",
    "template_jump_around_right",
    "template_opposite_right",
    "template_right",
)

SCAN_SPLIT_DIRECTORIES = {
    "simple": "simple_split",
    "length": "length_split",
    "addprim_jump": "add_prim_split",
    "addprim_turn_left": "add_prim_split",
    "filler_num0": "filler_split",
    "filler_num1": "filler_split",
    "filler_num2": "filler_split",
    "filler_num3": "filler_split",
    "template_around_right": "template_split",
    "template_jump_around_right": "template_split",
    "template_opposite_right": "template_split",
    "template_right": "template_split",
}


@dataclass
class ScanDataBundle:
    train: Dataset
    validation: Dataset
    test_id: Dataset
    test_ood: Dataset
    metadata: dict[str, Any]


PAIRING_STRATEGIES = (
    "none",
    "exact_target_match",
    "exact_target_match_then_repeat",
)


def load_scan_splits(
    dataset_name: str,
    split_name: str,
    validation_size: float,
    id_test_size: float,
    seed: int,
    max_train_examples: int | None = None,
    max_validation_examples: int | None = None,
    max_test_id_examples: int | None = None,
    max_test_ood_examples: int | None = None,
) -> ScanDataBundle:
    if validation_size <= 0 or id_test_size <= 0:
        raise ValueError("validation_size and id_test_size must both be > 0 for explicit ID evaluation.")
    if validation_size + id_test_size >= 1.0:
        raise ValueError("validation_size + id_test_size must be < 1.0.")

    try:
        dataset = _load_dataset_dict(dataset_name=dataset_name, split_name=split_name)
    except Exception as exc:
        common = ", ".join(COMMON_SCAN_SPLITS)
        raise RuntimeError(
            f"Failed to load dataset={dataset_name!r} split_name={split_name!r}. "
            f"Common SCAN splits include: {common}."
        ) from exc

    if not isinstance(dataset, DatasetDict):
        raise TypeError("Expected Hugging Face load_dataset(...) to return a DatasetDict.")
    if "train" not in dataset or "test" not in dataset:
        raise ValueError("SCAN dataset must expose 'train' and 'test' splits.")

    original_train = dataset["train"]
    test_ood = dataset["test"]

    train_and_validation = original_train.train_test_split(test_size=validation_size, seed=seed)
    validation = train_and_validation["test"]
    remaining_train = train_and_validation["train"]

    relative_id_test_size = id_test_size / (1.0 - validation_size)
    train_and_test_id = remaining_train.train_test_split(test_size=relative_id_test_size, seed=seed)
    train = _limit_dataset(train_and_test_id["train"], max_train_examples, seed=seed)
    validation = _limit_dataset(validation, max_validation_examples, seed=seed)
    test_id = _limit_dataset(train_and_test_id["test"], max_test_id_examples, seed=seed)
    test_ood = _limit_dataset(test_ood, max_test_ood_examples, seed=seed)

    metadata = {
        "dataset_name": dataset_name,
        "split_name": split_name,
        "input_field": "commands",
        "target_field": "actions",
        "ood_is_compositional": split_name != "simple",
        "id_description": "Held-out slice of the SCAN training split.",
        "ood_description": f"Benchmark test split for SCAN config '{split_name}'.",
        "num_train_examples": len(train),
        "num_validation_examples": len(validation),
        "num_test_id_examples": len(test_id),
        "num_test_ood_examples": len(test_ood),
    }

    return ScanDataBundle(
        train=train,
        validation=validation,
        test_id=test_id,
        test_ood=test_ood,
        metadata=metadata,
    )


def _limit_dataset(dataset: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None:
        return dataset
    if limit <= 0:
        raise ValueError("Dataset limits must be positive integers when provided.")
    if len(dataset) <= limit:
        return dataset
    shuffled = dataset.shuffle(seed=seed)
    return shuffled.select(range(limit))


def _load_dataset_dict(dataset_name: str, split_name: str) -> DatasetDict:
    if dataset_name != "scan":
        dataset = load_dataset(dataset_name, split_name)
        if not isinstance(dataset, DatasetDict):
            raise TypeError("Expected Hugging Face load_dataset(...) to return a DatasetDict.")
        return dataset

    if split_name not in SCAN_SPLIT_DIRECTORIES:
        common = ", ".join(COMMON_SCAN_SPLITS)
        raise ValueError(f"Unsupported SCAN split {split_name!r}. Available splits: {common}.")

    directory = SCAN_SPLIT_DIRECTORIES[split_name]
    data_files = {
        split: SCAN_DATA_URL.format(directory=directory, split=split, config=split_name)
        for split in ("train", "test")
    }
    raw_dataset = load_dataset("text", data_files=data_files)
    if not isinstance(raw_dataset, DatasetDict):
        raise TypeError("Expected text dataset loader to return a DatasetDict.")

    parsed_dataset = DatasetDict()
    for split_name_key, split_dataset in raw_dataset.items():
        cleaned_split = split_dataset.map(
            _parse_scan_line,
            remove_columns=split_dataset.column_names,
            desc=f"Parsing SCAN {split_name}:{split_name_key}",
        )
        cleaned_split = cleaned_split.filter(
            lambda example: example["commands"] is not None,
            desc=f"Filtering malformed SCAN rows for {split_name}:{split_name_key}",
        )
        parsed_dataset[split_name_key] = cleaned_split

    return parsed_dataset


def _parse_scan_line(example: dict[str, str]) -> dict[str, str | None]:
    line = example["text"].strip()
    if not line.startswith("IN: ") or " OUT: " not in line:
        return {"commands": None, "actions": None}

    commands, actions = line[len("IN: ") :].split(" OUT: ", 1)
    return {
        "commands": commands.strip(),
        "actions": actions.strip(),
    }


def _extract_text_fields(batch: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    commands = [command.strip() for command in batch["commands"]]
    actions = [action.strip() for action in batch["actions"]]
    return commands, actions


def tokenize_scan_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    max_input_length: int,
    max_target_length: int,
) -> Dataset:
    if len(dataset) == 0:
        raise ValueError("Cannot tokenize an empty dataset.")

    def preprocess_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        commands, actions = _extract_text_fields(batch)
        model_inputs = tokenizer(
            commands,
            max_length=max_input_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=actions,
            max_length=max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        if "paired_commands" in batch:
            paired_commands = [
                (paired_command or command).strip()
                for command, paired_command in zip(commands, batch["paired_commands"])
            ]
            paired_inputs = tokenizer(
                paired_commands,
                max_length=max_input_length,
                truncation=True,
            )
            model_inputs["paired_input_ids"] = paired_inputs["input_ids"]
            model_inputs["paired_attention_mask"] = paired_inputs["attention_mask"]
            pair_available = batch.get("pair_available")
            if pair_available is None:
                model_inputs["pair_available"] = [int(command != paired_command) for command, paired_command in zip(commands, paired_commands)]
            else:
                model_inputs["pair_available"] = [int(bool(value)) for value in pair_available]
        return model_inputs

    return dataset.map(
        preprocess_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing SCAN dataset",
    )


def attach_scan_semantic_pairs(
    dataset: Dataset,
    pairing_strategy: str = "exact_target_match_then_repeat",
) -> Dataset:
    if pairing_strategy not in PAIRING_STRATEGIES:
        valid = ", ".join(PAIRING_STRATEGIES)
        raise ValueError(f"Unsupported pairing_strategy={pairing_strategy!r}. Valid options: {valid}.")
    if pairing_strategy == "none":
        return dataset
    if len(dataset) == 0:
        raise ValueError("Cannot attach semantic pairs to an empty dataset.")

    commands = [str(command).strip() for command in dataset["commands"]]
    actions = [str(action).strip() for action in dataset["actions"]]

    action_to_commands: dict[str, list[str]] = {}
    for command, action in zip(commands, actions):
        action_to_commands.setdefault(action, []).append(command)

    paired_commands: list[str] = []
    pair_available: list[bool] = []
    pair_source: list[str] = []

    for command, action in zip(commands, actions):
        paired_command, source = _find_semantic_pair(
            command=command,
            action=action,
            action_to_commands=action_to_commands,
            pairing_strategy=pairing_strategy,
        )
        if paired_command is None:
            paired_commands.append(command)
            pair_available.append(False)
            pair_source.append("none")
            continue

        paired_commands.append(paired_command)
        pair_available.append(True)
        pair_source.append(source)

    updated_dataset = dataset
    for column_name in ("paired_commands", "pair_available", "pair_source"):
        if column_name in updated_dataset.column_names:
            updated_dataset = updated_dataset.remove_columns(column_name)

    updated_dataset = updated_dataset.add_column("paired_commands", paired_commands)
    updated_dataset = updated_dataset.add_column("pair_available", pair_available)
    updated_dataset = updated_dataset.add_column("pair_source", pair_source)
    return updated_dataset


def _find_semantic_pair(
    command: str,
    action: str,
    action_to_commands: dict[str, list[str]],
    pairing_strategy: str,
) -> tuple[str | None, str]:
    paired_command = _pick_exact_target_match(command, action_to_commands.get(action, []))
    if paired_command is not None:
        return paired_command, "dataset_match"

    if pairing_strategy == "exact_target_match_then_repeat":
        repeated_form = _rewrite_simple_repetition(command)
        if repeated_form is not None:
            return repeated_form, "repeat_rewrite"

    return None, "none"


def _pick_exact_target_match(command: str, candidates: list[str]) -> str | None:
    alternatives = sorted({candidate.strip() for candidate in candidates if candidate.strip() != command})
    if not alternatives:
        return None
    return alternatives[0]


def _rewrite_simple_repetition(command: str) -> str | None:
    command = command.strip()
    if " after " in command:
        return None

    repeated_parts = command.split(" and ")
    if len(repeated_parts) in {2, 3} and len(set(repeated_parts)) == 1:
        repeat_word = "twice" if len(repeated_parts) == 2 else "thrice"
        compressed = f"{repeated_parts[0]} {repeat_word}"
        if compressed != command:
            return compressed

    if " and " in command:
        return None

    if command.endswith(" twice"):
        base_command = command[: -len(" twice")].strip()
        if base_command:
            return f"{base_command} and {base_command}"
    if command.endswith(" thrice"):
        base_command = command[: -len(" thrice")].strip()
        if base_command:
            return f"{base_command} and {base_command} and {base_command}"

    return None
