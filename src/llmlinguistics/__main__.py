import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .processed_document import process_documents
from .data_loader import load_documents
from .metric_calculator import calculate_metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calculate linguistic metrics for dataset files or folders."
    )
    parser.add_argument(
        "inputs",
        metavar="PATH",
        nargs="+",
        type=Path,
        help="One or more dataset files or folders.",
    )
    args = parser.parse_args(argv)

    missing_paths = [path for path in args.inputs if not path.exists()]
    if missing_paths:
        parser.error("input path does not exist: " + ", ".join(map(str, missing_paths)))

    # Each input is treated as its own dataset so results can be compared.
    results = {
        str(path): calculate_metrics(process_documents(load_documents([path])))
        for path in args.inputs
    }
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
