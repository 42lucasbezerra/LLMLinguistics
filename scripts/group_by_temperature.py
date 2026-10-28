"""Regroup AI Brown run folders by sampling temperature.

AI Brown names each run <mode>_<model>__<temperature x 100> (e.g. brown_chat_claude-3-haiku__100),
with one variant using a single underscore (brown_chat_gpt-35-turbo_default-system_100). This turns

    <source>/brown_chat_claude-3-haiku__0/
    <source>/brown_chat_claude-3-haiku__100/

into

    <dest>/temperature_0/brown_chat_claude-3-haiku/
    <dest>/temperature_100/brown_chat_claude-3-haiku/

so each temperature folder can be passed to the CLI as one comparison of models. Files are hard
linked (no extra disk space) and fall back to copies where linking is not possible.

Usage: python scripts/group_by_temperature.py SOURCE DEST
"""

import argparse
import os
import re
import shutil
from pathlib import Path

RUN_NAME = re.compile(r"^(?P<model>.+?)_{1,2}(?P<temperature>\d+)$")


def group_by_temperature(source: Path, dest: Path) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for run in sorted(p for p in source.iterdir() if p.is_dir()):
        match = RUN_NAME.match(run.name)
        if match is None:
            print(f"skipping {run.name}: no temperature suffix")
            continue
        temperature, model = match["temperature"], match["model"]
        target = dest / f"temperature_{temperature}" / model
        if target.exists():
            raise FileExistsError(f"{target} already exists")
        for file in sorted(p for p in run.rglob("*") if p.is_file()):
            out = target / file.relative_to(run)
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(file, out)
            except OSError:
                shutil.copy2(file, out)
        groups.setdefault(temperature, []).append(model)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="folder of AI Brown run folders")
    parser.add_argument("dest", type=Path, help="folder to create the temperature_<t> folders in")
    args = parser.parse_args()
    groups = group_by_temperature(args.source, args.dest)
    for temperature in sorted(groups, key=int):
        print(f"temperature_{temperature}: {len(groups[temperature])} models")


if __name__ == "__main__":
    main()
