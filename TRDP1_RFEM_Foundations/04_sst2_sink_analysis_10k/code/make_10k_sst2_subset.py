"""Create a deterministic 10k labeled SST-2 subset.

The SST-2 validation split has only 872 rows and the test split is unlabeled,
so this script creates a 10,000-row labeled subset from train.tsv.

Default behavior:
    - source: data/SST-2/train.tsv
    - output: data/SST-2/sst2_train_10k_seed42.tsv
    - sampling: stratified by label, preserving the train label distribution
    - seed: 42
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data" / "SST-2"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "sst2_train_10k_seed42.tsv"
DEFAULT_SUMMARY = SCRIPT_DIR / "outputs" / "sst2_train_10k_seed42_summary.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a deterministic 10k SST-2 subset.")
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_DATA_DIR / "train.tsv",
        help="Source labeled SST-2 TSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output TSV path.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help="Markdown summary path.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10_000,
        help="Number of examples to sample.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling.",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Sample an equal number of positive and negative examples.",
    )
    return parser.parse_args()


def read_labeled_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Source TSV not found: {path}")

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if "sentence" not in (reader.fieldnames or []) or "label" not in (reader.fieldnames or []):
            raise ValueError("Source TSV must have 'sentence' and 'label' columns.")
        for source_row_id, row in enumerate(reader):
            sentence = (row.get("sentence") or "").strip()
            label = (row.get("label") or "").strip()
            if sentence == "" or label == "":
                continue
            rows.append(
                {
                    "source_row_id": str(source_row_id),
                    "sentence": sentence,
                    "label": label,
                }
            )
    return rows


def label_targets(counts: Counter[str], sample_size: int, balanced: bool) -> dict[str, int]:
    labels = sorted(counts.keys())
    if not labels:
        raise ValueError("No labels found in source data.")

    if balanced:
        base = sample_size // len(labels)
        targets = {label: base for label in labels}
        for label in labels[: sample_size - base * len(labels)]:
            targets[label] += 1
    else:
        total = sum(counts.values())
        raw_targets = {label: sample_size * counts[label] / total for label in labels}
        targets = {label: int(raw_targets[label]) for label in labels}
        remainder = sample_size - sum(targets.values())
        by_fraction = sorted(
            labels,
            key=lambda label: raw_targets[label] - targets[label],
            reverse=True,
        )
        for label in by_fraction[:remainder]:
            targets[label] += 1

    for label, target in targets.items():
        if target > counts[label]:
            raise ValueError(
                f"Cannot sample {target} rows for label {label}; only {counts[label]} available."
            )
    return targets


def sample_rows(rows: list[dict[str, str]], sample_size: int, seed: int, balanced: bool) -> list[dict[str, str]]:
    if sample_size <= 0:
        raise ValueError("--sample-size must be positive.")
    if sample_size > len(rows):
        raise ValueError(f"Requested {sample_size} rows, but source only has {len(rows)} rows.")

    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    counts = Counter(row["label"] for row in rows)
    targets = label_targets(counts, sample_size, balanced)
    rng = random.Random(seed)

    selected: list[dict[str, str]] = []
    for label, target in sorted(targets.items()):
        selected.extend(rng.sample(by_label[label], target))

    rng.shuffle(selected)
    return selected


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source_row_id", "sentence", "label"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_summary(
    path: Path,
    source: Path,
    output: Path,
    source_rows: list[dict[str, str]],
    subset_rows: list[dict[str, str]],
    seed: int,
    balanced: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source_counts = Counter(row["label"] for row in source_rows)
    subset_counts = Counter(row["label"] for row in subset_rows)
    label_names = {"0": "negative", "1": "positive"}

    rows = []
    for label in sorted(source_counts):
        rows.append(
            [
                label,
                label_names.get(label, "unknown"),
                str(source_counts[label]),
                f"{source_counts[label] / len(source_rows) * 100:.2f}%",
                str(subset_counts[label]),
                f"{subset_counts[label] / len(subset_rows) * 100:.2f}%",
            ]
        )

    text = "\n".join(
        [
            "# SST-2 10k Subset Summary",
            "",
            f"Source: `{source}`",
            f"Output: `{output}`",
            f"Seed: `{seed}`",
            f"Sampling: `{'balanced' if balanced else 'stratified_proportional'}`",
            "",
            f"Source rows: `{len(source_rows)}`",
            f"Subset rows: `{len(subset_rows)}`",
            "",
            markdown_table(
                [
                    "Label",
                    "Meaning",
                    "Source Count",
                    "Source %",
                    "Subset Count",
                    "Subset %",
                ],
                rows,
            ),
            "",
            "Use this file for a 10k labeled quantitative run:",
            "",
            "```bat",
            "sst2_quantitative_analysis\\run_quantitative_sink_analysis.bat "
            "--split-file sst2_quantitative_analysis\\data\\SST-2\\sst2_train_10k_seed42.tsv "
            "--split-name train_10k --run-name sst2_train_10k_sink_validation",
            "```",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_rows = read_labeled_rows(args.source)
    subset_rows = sample_rows(source_rows, args.sample_size, args.seed, args.balanced)
    write_tsv(args.output, subset_rows)
    write_summary(
        path=args.summary,
        source=args.source,
        output=args.output,
        source_rows=source_rows,
        subset_rows=subset_rows,
        seed=args.seed,
        balanced=args.balanced,
    )

    counts = Counter(row["label"] for row in subset_rows)
    print(f"Wrote {len(subset_rows)} rows to: {args.output}")
    print(f"Label counts: {dict(sorted(counts.items()))}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
