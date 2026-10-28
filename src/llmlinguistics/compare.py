"""Compare metrics.json results across runs: parallel-coordinates plots plus one CSV table.

Run it on the whole outputs folder (or any mix of folders and metrics.json files):

    python -m llmlinguistics.compare outputs

Every metrics.json found is one run, named after the folder it sits in.
"""

import argparse
import csv
import json
import logging
import math
import os
import re
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path

from .plotting import plot_metric_bars, plot_parallel_coordinates, run_colors

# Kept apart from the per-dataset outputs/ folder, which holds the runs being compared.
DEFAULT_OUTPUT_DIR = Path("comparison")
METRICS_FILE = "metrics.json"
DISTRIBUTION_STATS = ("count", "mean", "median", "std", "min", "max")

# Axis order and grouping, by flattened name. Metrics not listed here still get plotted, after
# these under "Other metrics", so new metrics show up without changes here.
GROUPS: dict[str, list[str]] = {
    "Size and vocabulary richness": ["word_count", "type_count", "guiraud_index", "mtld"],
    "Lexical diversity": [
        "distinct_1",
        "distinct_2",
        "distinct_3",
        "hapax_ratio",
        "normalized_shannon_entropy",
    ],
    # On its own: the slope is negative, so its bars hang below zero unlike every other metric.
    "Zipf slope": ["zipf_slope"],
    "Sentence length": [
        "message_statistics.words_per_sentence",
        "message_statistics.characters_per_sentence",
    ],
    "Message length": [
        "message_statistics.words_per_message",
        "message_statistics.characters_per_message",
        "message_statistics.sentences_per_message",
    ],
}

logger = logging.getLogger("llmlinguistics")


def find_metric_files(inputs: Sequence[Path]) -> list[Path]:
    """Expand folders into every metrics.json beneath them; files are taken as given."""
    files: list[Path] = []
    for path in inputs:
        files.extend(sorted(path.rglob(METRICS_FILE)) if path.is_dir() else [path])
    return list(dict.fromkeys(file.resolve() for file in files))


def run_names(files: Sequence[Path]) -> list[str]:
    """Name each run after its folder, relative to the folder all runs share.

    outputs/a/metrics.json and outputs/b/metrics.json give "a" and "b"; deeper layouts keep the
    distinguishing part of the path (e.g. "brown/claude"), so names are always distinct.
    """
    folders = [file.parent for file in files]
    if len(folders) == 1:
        return [folders[0].name]
    common = Path(os.path.commonpath(folders))
    names = [folder.relative_to(common).as_posix() for folder in folders]
    return [folder.name if name == "." else name for name, folder in zip(names, folders)]


def natural_key(text: str) -> list[object]:
    """Sort key that orders "run__2" before "run__10"."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def flatten(results: Mapping[str, object], prefix: str = "") -> dict[str, object]:
    """Flatten nested metrics to dotted names. A dict with a "mean" is kept whole as a distribution."""
    flat: dict[str, object] = {}
    for key, value in results.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and "mean" in value:
            flat[name] = dict(value)
        elif isinstance(value, Mapping):
            flat.update(flatten(value, prefix=f"{name}."))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[name] = value
    return flat


def upgrade(metrics: dict[str, object]) -> dict[str, object]:
    """Bring metrics.json files from before normalized_shannon_entropy replaced shannon_entropy up to date."""
    entropy, types = metrics.pop("shannon_entropy", None), metrics.get("type_count")
    if "normalized_shannon_entropy" not in metrics and entropy is not None and types and types > 1:
        metrics["normalized_shannon_entropy"] = entropy / math.log2(types)
    return metrics


def load_runs(files: Sequence[Path]) -> dict[str, dict[str, object]]:
    """Load each metrics.json as {run name: flattened metrics}, ordered by run name."""
    runs = {
        name: upgrade(flatten(json.loads(file.read_text(encoding="utf-8"))))
        for name, file in zip(run_names(files), files)
    }
    return {name: runs[name] for name in sorted(runs, key=natural_key)}


def group_metrics(runs: Mapping[str, Mapping[str, object]]) -> dict[str, list[str]]:
    """Order the metrics present into GROUPS, then "Other metrics" for any not listed there."""
    all_metrics = list(dict.fromkeys(name for metrics in runs.values() for name in metrics))
    groups = {title: [name for name in names if name in all_metrics] for title, names in GROUPS.items()}
    grouped = {name for names in GROUPS.values() for name in names}
    groups["Other metrics"] = [name for name in all_metrics if name not in grouped]
    return {title: names for title, names in groups.items() if names}


def metric_values(runs: Mapping[str, Mapping[str, object]]) -> dict[str, dict[str, object]]:
    """Arrange values as {metric: {run: value}}."""
    values: dict[str, dict[str, object]] = {}
    for run, metrics in runs.items():
        for name, value in metrics.items():
            values.setdefault(name, {})[run] = value
    return values


def axis_values(runs: Mapping[str, Mapping[str, object]]) -> dict[str, dict[str, object]]:
    """Like metric_values, but with each distribution reduced to its mean (one point per axis)."""
    return {
        name: {run: value.get("mean") if isinstance(value, Mapping) else value for run, value in by_run.items()}
        for name, by_run in metric_values(runs).items()
    }


def axis_label(name: str, value: object) -> str:
    """Short, wrapped caption: "message_statistics.words_per_sentence" -> "words per sentence (average)"."""
    label = textwrap.fill(name.rsplit(".", 1)[-1].replace("_", " "), width=14)
    return f"{label}\n(average)" if isinstance(value, Mapping) else label


def write_table(runs: Mapping[str, Mapping[str, object]], path: Path) -> None:
    """Write one row per run and one column per metric; distributions get a column per statistic."""
    rows = []
    for run, metrics in runs.items():
        row: dict[str, object] = {"run": run}
        for name, value in metrics.items():
            if isinstance(value, Mapping):
                row.update({f"{name}.{stat}": value[stat] for stat in DISTRIBUTION_STATS if stat in value})
            else:
                row[name] = value
        rows.append(row)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare metrics across runs: parallel-coordinates plots and a CSV table."
    )
    parser.add_argument(
        "inputs",
        metavar="PATH",
        nargs="+",
        type=Path,
        help=(
            f"Folders to search for {METRICS_FILE} files (e.g. the whole outputs folder), or "
            f"{METRICS_FILE} files. Each file is one run, named after its folder."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Where to write comparison.png, one PNG per metric group, and comparison.csv "
            f"(default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    output_dir = args.output_dir or DEFAULT_OUTPUT_DIR

    missing_paths = [path for path in args.inputs if not path.exists()]
    if missing_paths:
        parser.error("input path does not exist: " + ", ".join(map(str, missing_paths)))
    files = find_metric_files(args.inputs)
    if not files:
        parser.error(f"no {METRICS_FILE} found in: " + ", ".join(map(str, args.inputs)))

    runs = load_runs(files)
    logger.info("Comparing %d run(s): %s", len(runs), ", ".join(runs))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_table(runs, output_dir / "comparison.csv")

    first_values = {name: value for metrics in reversed(runs.values()) for name, value in metrics.items()}
    labels = {name: axis_label(name, value) for name, value in first_values.items()}
    groups = group_metrics(runs)
    colors = run_colors(list(runs))
    across = f"across {len(runs)} run{'s' if len(runs) != 1 else ''}"
    plot_parallel_coordinates(
        axis_values(runs), groups, labels, output_dir / "comparison.png", title=f"Metrics {across}",
        colors=colors,
    )
    logger.info("All metrics -> %s", output_dir / "comparison.png")
    # Each group again as bar charts, which compare sizes from zero.
    values = metric_values(runs)
    for group, names in groups.items():
        path = output_dir / f"{slugify(group)}.png"
        plot_metric_bars(
            {name: values[name] for name in names}, labels, path, title=f"{group} {across}", colors=colors
        )
        logger.info("  %s -> %s", group, path)
    logger.info("Table of every metric -> %s", output_dir / "comparison.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
