from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval.scan_shared import DecodedScanText, normalize_text, tokenize_text


PATTERN_KEYWORDS = [
    "and",
    "after",
    "twice",
    "thrice",
    "around",
    "opposite",
    "left",
    "right",
]

PRIMARY_BUCKET_PRIORITY = [
    "around",
    "opposite",
    "after",
    "and",
    "thrice",
    "twice",
    "left",
    "right",
]


def _tokenize(text: str) -> list[str]:
    return tokenize_text(text)


def build_prediction_records(
    raw_dataset: Any,
    predictions: list[DecodedScanText],
    split_name: str,
    distribution: str,
) -> list[dict[str, Any]]:
    if len(raw_dataset) != len(predictions):
        raise ValueError("Raw dataset and predictions must have the same length.")

    records: list[dict[str, Any]] = []
    for index, (example, prediction) in enumerate(zip(raw_dataset, predictions)):
        input_text = normalize_text(example["commands"])
        target_text = normalize_text(example["actions"])
        input_tokens = _tokenize(input_text)
        target_tokens = _tokenize(target_text)
        keyword_flags = {f"contains_{keyword}": keyword in input_tokens for keyword in PATTERN_KEYWORDS}
        records.append(
            {
                "index": index,
                "split": split_name,
                "distribution": distribution,
                "input_text": input_text,
                "target_text": target_text,
                "raw_predicted_text": prediction.raw_text,
                "predicted_text": prediction.normalized_text,
                "exact_match": prediction.normalized_text == target_text,
                "has_illegal_tokens": bool(prediction.illegal_tokens),
                "illegal_tokens": " ".join(prediction.illegal_tokens),
                "example_length_input": len(input_tokens),
                "example_length_generated": len(prediction.tokens),
                "example_length_target": len(target_tokens),
                "primary_pattern_bucket": assign_primary_pattern_bucket(input_tokens),
                **keyword_flags,
            }
        )
    return records


def assign_primary_pattern_bucket(tokens: list[str]) -> str:
    token_set = set(tokens)
    for keyword in PRIMARY_BUCKET_PRIORITY:
        if keyword in token_set:
            return keyword
    return "other"


def build_length_records(datasets_by_split: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split_name, dataset in datasets_by_split.items():
        for example in dataset:
            input_text = normalize_text(example["commands"])
            rows.append(
                {
                    "split": split_name,
                    "example_length_input": len(_tokenize(input_text)),
                }
            )
    return rows


def dataframe_from_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(records)


def build_summary_metrics(
    config: dict[str, Any],
    prediction_df: pd.DataFrame,
    counts: dict[str, int],
    checkpoint_dir: str,
) -> dict[str, Any]:
    metrics_by_split: dict[str, dict[str, Any]] = {}
    for split_name in ["validation", "test_id", "test_ood"]:
        split_df = prediction_df[prediction_df["split"] == split_name]
        if split_df.empty:
            continue
        metrics_by_split[split_name] = {
            "exact_match": float(split_df["exact_match"].mean()),
            "num_examples": int(len(split_df)),
            "num_correct": int(split_df["exact_match"].sum()),
            "num_illegal_predictions": int(split_df["has_illegal_tokens"].sum()),
            "illegal_prediction_rate": float(split_df["has_illegal_tokens"].mean()),
            "illegal_prediction_percent": float(split_df["has_illegal_tokens"].mean() * 100.0),
            "avg_generated_length": float(split_df["example_length_generated"].mean()),
            "avg_target_length": float(split_df["example_length_target"].mean()),
        }

    slice_metrics = build_slice_metrics(prediction_df)
    failure_buckets = build_failure_bucket_summary(prediction_df)

    id_accuracy = metrics_by_split.get("test_id", {}).get("exact_match", 0.0)
    ood_accuracy = metrics_by_split.get("test_ood", {}).get("exact_match", 0.0)

    return {
        "experiment_name": config["experiment_name"],
        "dataset_name": config["dataset_name"],
        "split_name": config["split_name"],
        "checkpoint_dir": str(Path(checkpoint_dir).resolve()),
        "counts": counts,
        "metrics_by_split": metrics_by_split,
        "id_exact_match": id_accuracy,
        "ood_exact_match": ood_accuracy,
        "ood_gap_vs_id": id_accuracy - ood_accuracy,
        "slice_metrics": slice_metrics,
        "failure_buckets": failure_buckets,
    }


def build_slice_metrics(prediction_df: pd.DataFrame) -> dict[str, dict[str, dict[str, Any]]]:
    slice_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    for split_name, split_df in prediction_df.groupby("split"):
        split_metrics: dict[str, dict[str, Any]] = {}
        for keyword in PATTERN_KEYWORDS:
            column_name = f"contains_{keyword}"
            keyword_df = split_df[split_df[column_name]]
            count = int(len(keyword_df))
            exact_match = float(keyword_df["exact_match"].mean()) if count > 0 else None
            split_metrics[keyword] = {
                "count": count,
                "exact_match": exact_match,
            }
        slice_metrics[split_name] = split_metrics
    return slice_metrics


def build_failure_bucket_summary(prediction_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    failed_df = prediction_df[~prediction_df["exact_match"]]
    for split_name, split_df in failed_df.groupby("split"):
        counts = split_df["primary_pattern_bucket"].value_counts().sort_values(ascending=False)
        summary[split_name] = {str(bucket): int(count) for bucket, count in counts.items()}
    return summary


def save_predictions_csv(prediction_df: pd.DataFrame, output_path: str | Path) -> None:
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(output_file, index=False)


def save_plots(
    prediction_df: pd.DataFrame,
    length_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    plots_dir = Path(output_dir).expanduser().resolve() / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_accuracy_by_split(prediction_df, plots_dir / "accuracy_by_split.png")
    plot_input_length_histogram(length_df, plots_dir / "input_length_histogram.png")
    plot_exact_match_vs_length(prediction_df, plots_dir / "exact_match_vs_input_length.png")
    plot_accuracy_by_pattern(prediction_df, plots_dir / "accuracy_by_pattern.png")
    plot_failure_buckets(prediction_df, plots_dir / "failure_buckets.png")


def plot_accuracy_by_split(prediction_df: pd.DataFrame, output_path: Path) -> None:
    split_order = ["validation", "test_id", "test_ood"]
    grouped = prediction_df.groupby("split")["exact_match"].mean().reindex(split_order).dropna()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(grouped.index, grouped.values, color=["#4C78A8", "#72B7B2", "#E45756"][: len(grouped)])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Exact-match accuracy")
    ax.set_title("Accuracy by Split")
    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_input_length_histogram(length_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for split_name in ["train", "validation", "test_id", "test_ood"]:
        split_df = length_df[length_df["split"] == split_name]
        if split_df.empty:
            continue
        ax.hist(
            split_df["example_length_input"],
            bins=20,
            alpha=0.45,
            label=split_name,
        )
    ax.set_xlabel("Input length (tokens)")
    ax.set_ylabel("Count")
    ax.set_title("Input Length Distribution")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_exact_match_vs_length(prediction_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for split_name in ["validation", "test_id", "test_ood"]:
        split_df = prediction_df[prediction_df["split"] == split_name]
        if split_df.empty:
            continue
        grouped = (
            split_df.groupby("example_length_input")["exact_match"]
            .mean()
            .sort_index()
        )
        ax.plot(grouped.index, grouped.values, marker="o", linewidth=1.5, label=split_name)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Input length (tokens)")
    ax.set_ylabel("Exact-match rate")
    ax.set_title("Exact Match vs Input Length")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_accuracy_by_pattern(prediction_df: pd.DataFrame, output_path: Path) -> None:
    split_order = ["validation", "test_id", "test_ood"]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(PATTERN_KEYWORDS))
    width = 0.25

    for offset, split_name in enumerate(split_order):
        split_df = prediction_df[prediction_df["split"] == split_name]
        values: list[float] = []
        for keyword in PATTERN_KEYWORDS:
            keyword_df = split_df[split_df[f"contains_{keyword}"]]
            values.append(float(keyword_df["exact_match"].mean()) if not keyword_df.empty else np.nan)
        ax.bar(x + (offset - 1) * width, values, width=width, label=split_name)

    ax.set_xticks(x)
    ax.set_xticklabels(PATTERN_KEYWORDS, rotation=30, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Exact-match accuracy")
    ax.set_title("Accuracy by SCAN Pattern Keyword")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_failure_buckets(prediction_df: pd.DataFrame, output_path: Path) -> None:
    failed_df = prediction_df[~prediction_df["exact_match"]]
    split_order = ["validation", "test_id", "test_ood"]
    bucket_order = PRIMARY_BUCKET_PRIORITY + ["other"]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(bucket_order))
    width = 0.25

    for offset, split_name in enumerate(split_order):
        split_df = failed_df[failed_df["split"] == split_name]
        counts = split_df["primary_pattern_bucket"].value_counts()
        values = [int(counts.get(bucket, 0)) for bucket in bucket_order]
        ax.bar(x + (offset - 1) * width, values, width=width, label=split_name)

    ax.set_xticks(x)
    ax.set_xticklabels(bucket_order, rotation=30, ha="right")
    ax.set_ylabel("Failed examples")
    ax.set_title("Failure Buckets")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_run_summary(
    config: dict[str, Any],
    metrics: dict[str, Any],
    prediction_df: pd.DataFrame,
    output_path: str | Path,
    config_path: str | None = None,
) -> None:
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    worst_slices = get_worst_slices(metrics["slice_metrics"])
    failed_examples = get_failed_examples(prediction_df)

    lines = [
        f"# Run Summary: {config['experiment_name']}",
        "",
        "## Config",
        "",
        f"- Config path: `{config_path}`" if config_path else "- Config path: inline config",
        f"- Model: `{config['model_name']}`",
        f"- Dataset: `{config['dataset_name']}` / split `{config['split_name']}`",
        f"- Seed: `{config['seed']}`",
        f"- Batch size: `{config['batch_size']}`",
        f"- Num epochs: `{config['num_train_epochs']}`",
        "",
        "## Dataset Sizes",
        "",
        f"- Train: `{metrics['counts']['train']}`",
        f"- Validation: `{metrics['counts']['validation']}`",
        f"- Test ID: `{metrics['counts']['test_id']}`",
        f"- Test OOD: `{metrics['counts']['test_ood']}`",
        "",
        "## Main Metrics",
        "",
        f"- Validation exact match: `{metrics['metrics_by_split'].get('validation', {}).get('exact_match', 0.0):.4f}`",
        f"- ID exact match: `{metrics['id_exact_match']:.4f}`",
        f"- OOD exact match: `{metrics['ood_exact_match']:.4f}`",
        f"- OOD gap vs ID: `{metrics['ood_gap_vs_id']:.4f}`",
        "",
        "## Output Legality",
        "",
        f"- Validation illegal prediction percent: `{metrics['metrics_by_split'].get('validation', {}).get('illegal_prediction_percent', 0.0):.2f}`",
        f"- ID illegal prediction percent: `{metrics['metrics_by_split'].get('test_id', {}).get('illegal_prediction_percent', 0.0):.2f}`",
        f"- OOD illegal prediction percent: `{metrics['metrics_by_split'].get('test_ood', {}).get('illegal_prediction_percent', 0.0):.2f}`",
        "",
        "## Slice Accuracies",
        "",
    ]

    slice_lines = format_slice_metrics(metrics["slice_metrics"])
    if slice_lines:
        lines.extend(slice_lines)
    else:
        lines.append("- No slice metrics available.")

    lines.extend(
        [
            "",
        "## Worst-Performing Slices",
        "",
        ]
    )

    if worst_slices:
        for item in worst_slices:
            lines.append(
                f"- `{item['split']}` / `{item['keyword']}`: accuracy `{item['exact_match']:.4f}` over `{item['count']}` examples"
            )
    else:
        lines.append("- No slice examples available.")

    lines.extend(["", "## Failure Buckets", ""])
    failure_buckets = metrics["failure_buckets"]
    if failure_buckets:
        for split_name in ["validation", "test_id", "test_ood"]:
            split_buckets = failure_buckets.get(split_name)
            if not split_buckets:
                continue
            top_items = list(split_buckets.items())[:5]
            summary = ", ".join(f"{bucket}: {count}" for bucket, count in top_items)
            lines.append(f"- `{split_name}`: {summary}")
    else:
        lines.append("- No failed examples.")

    lines.extend(["", "## Example Failures", ""])
    if failed_examples:
        for example in failed_examples:
            lines.extend(
                [
                    f"### {example['split']} example {example['index']}",
                    "",
                    f"- Input: `{example['input_text']}`",
                    f"- Target: `{example['target_text']}`",
                    f"- Raw prediction: `{example['raw_predicted_text']}`",
                    f"- Prediction: `{example['predicted_text']}`",
                    f"- Illegal tokens: `{example['illegal_tokens']}`",
                    "",
                ]
            )
    else:
        lines.append("- No failed examples saved.")

    lines.extend(
        [
            "## Outputs",
            "",
            "- Metrics: `metrics.json`",
            "- Predictions: `predictions.csv`",
            "- Debug predictions: `debug_predictions.txt`",
            "- Plots: `plots/`",
        ]
    )

    output_file.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def get_worst_slices(slice_metrics: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for split_name, metrics_by_keyword in slice_metrics.items():
        for keyword, keyword_metrics in metrics_by_keyword.items():
            exact_match = keyword_metrics["exact_match"]
            count = keyword_metrics["count"]
            if exact_match is None or count == 0:
                continue
            items.append(
                {
                    "split": split_name,
                    "keyword": keyword,
                    "exact_match": float(exact_match),
                    "count": int(count),
                }
            )
    items.sort(key=lambda item: (item["exact_match"], -item["count"], item["split"], item["keyword"]))
    return items[:5]


def format_slice_metrics(slice_metrics: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    lines: list[str] = []
    for split_name in ["validation", "test_id", "test_ood"]:
        split_metrics = slice_metrics.get(split_name)
        if not split_metrics:
            continue
        formatted_parts: list[str] = []
        for keyword in PATTERN_KEYWORDS:
            keyword_metrics = split_metrics.get(keyword)
            if not keyword_metrics:
                continue
            count = int(keyword_metrics["count"])
            exact_match = keyword_metrics["exact_match"]
            accuracy_text = f"{exact_match:.4f}" if exact_match is not None else "n/a"
            formatted_parts.append(f"{keyword}: {accuracy_text} (n={count})")
        if formatted_parts:
            lines.append(f"- `{split_name}`: " + ", ".join(formatted_parts))
    return lines


def get_failed_examples(prediction_df: pd.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
    failed_df = prediction_df[~prediction_df["exact_match"]]
    if failed_df.empty:
        return []

    preferred_order = {"test_ood": 0, "test_id": 1, "validation": 2}
    failed_df = failed_df.copy()
    failed_df["sort_key"] = failed_df["split"].map(preferred_order).fillna(99)
    failed_df = failed_df.sort_values(["sort_key", "example_length_input"], ascending=[True, False])
    columns = ["index", "split", "input_text", "target_text", "predicted_text"]
    if "raw_predicted_text" in failed_df.columns:
        columns.insert(4, "raw_predicted_text")
    if "illegal_tokens" in failed_df.columns:
        columns.append("illegal_tokens")
    return failed_df[columns].head(limit).to_dict(orient="records")


def save_debug_predictions(prediction_df: pd.DataFrame, output_path: str | Path, per_split: int = 20) -> None:
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for split_name in ["validation", "test_id", "test_ood"]:
        split_df = prediction_df[prediction_df["split"] == split_name].head(per_split)
        lines.extend([f"## {split_name}", ""])
        if split_df.empty:
            lines.extend(["No examples available.", ""])
            continue

        for _, row in split_df.iterrows():
            lines.extend(
                [
                    f"### example {int(row['index'])}",
                    f"input: {row['input_text']}",
                    f"target: {row['target_text']}",
                    f"raw_prediction: {row['raw_predicted_text']}",
                    f"normalized_prediction: {row['predicted_text']}",
                    f"illegal_tokens: {row['illegal_tokens']}",
                    f"exact_match: {bool(row['exact_match'])}",
                    "",
                ]
            )

    output_file.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
