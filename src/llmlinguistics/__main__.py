import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .processed_document import process_documents
from .data_loader import load_documents
from .metric_calculator import calculate_metrics
from .metrics.base import all_tokens
from .metrics.zipf import zipf_table

DEFAULT_OUTPUT_DIR = Path("outputs")


def write_zipf_table(rows: list[dict[str, object]], path: Path) -> None:
    """Write a Zipf table (see metrics.zipf.zipf_table) as CSV."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "word", "count", "frequency"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calculate linguistic metrics for dataset files or folders."
    )
    parser.add_argument(
        "inputs",
        metavar="PATH",
        nargs="+",
        type=Path,
        help="One or more dataset files or folders. Each is named after its file or folder name.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Where to write metrics/<dataset>.json and zipf/<dataset>.csv "
            f"(default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    args = parser.parse_args(argv)
    output_dir = args.output_dir or DEFAULT_OUTPUT_DIR

    missing_paths = [path for path in args.inputs if not path.exists()]
    if missing_paths:
        parser.error("input path does not exist: " + ", ".join(map(str, missing_paths)))

    # Each input is a dataset named after its file or folder; names must be unique so outputs don't clash.
    names = [path.stem for path in args.inputs]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        parser.error("inputs must have distinct names, but these repeat: " + ", ".join(duplicates))

    metrics_dir = output_dir / "metrics"
    zipf_dir = output_dir / "zipf"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    zipf_dir.mkdir(parents=True, exist_ok=True)

    # Each input is treated as its own dataset so results can be compared.
    for name, path in zip(names, args.inputs):
        processed_documents = process_documents(load_documents([path]))
        results = calculate_metrics(processed_documents)
        (metrics_dir / f"{name}.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        write_zipf_table(zipf_table(all_tokens(processed_documents)), zipf_dir / f"{name}.csv")
        print(f"{name}: wrote {metrics_dir / name}.json and {zipf_dir / name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
