# LLMLinguistics

Scaffolding for analyzing human-generated and LLM-generated language datasets.

(This README was written entirely by Claude Opus 5.5)

## Run

Install the project in editable mode, then pass one or more dataset files or folders:

```powershell
python -m pip install -r requirements.txt   # same as: python -m pip install -e .[dev]
python -m llmlinguistics path\to\human_dataset path\to\llm_dataset.txt
```

Results are written to `outputs/` (gitignored; change it with `--output-dir`), one folder per dataset:

- `outputs/<dataset>/metrics.json`: every metric for that dataset.
- `outputs/<dataset>/zipf.csv`: the Zipf table. Every word is listed from most to least frequent, with columns `rank, word, count, frequency` (frequency = count / total tokens). This is the data behind `zipf_slope`.
- `outputs/<dataset>/zipf.png`: log-log plot of frequency against rank, with a dashed reference line for ideal Zipf's law (slope -1) anchored at the most frequent word.

A dataset is named after its file or folder name (without extension), so input names must be distinct. A folder containing only subfolders is treated as a collection: each subfolder becomes its own dataset, named `<folder>/<subfolder>`, so you can pass a whole folder of runs at once and its results stay together:

```powershell
python -m llmlinguistics "data\AI Brown v2\AI_Brown_plain_texts_cleaned_by_temperature\temperature_0"
```

This writes `outputs/temperature_0/<model>/` for each model. To make those per-temperature folders from the AI Brown run folders (`<model>__<temperature x 100>`), run `python scripts/group_by_temperature.py SOURCE DEST`.

Each dataset gets its own set of results, so datasets can be compared side by side (see [Compare runs](#compare-runs)).

Many metrics depend on text length, so only each dataset's first `--max-tokens` word tokens are analysed, in file order. The default is 300,000.

## Compare runs

Once several datasets have results, compare them all at once:

```powershell
python -m llmlinguistics.compare outputs
```

Every `metrics.json` found under the given folders (or passed directly) is one run, named after its folder relative to the folder the runs share (e.g. `brown_chat_claude-3-haiku__0`, or `brown/claude` for deeper layouts). Results go to `comparison/` (gitignored, separate from `outputs/`; change it with `--output-dir`):

- `comparison.png`: a parallel-coordinates plot. Each metric is a vertical axis with its own scale, grouped under a heading (size and vocabulary richness, lexical diversity, Zipf slope, sentence length, message length), and each run is one coloured line across them. `message_statistics` axes show the average. Metrics not in a known group (see `GROUPS` in `compare.py`) get axes under "Other metrics".
- One PNG per metric group (e.g. `lexical_diversity.png`): a row of narrow bar charts, one per metric, each with its own y-axis from zero and one bar per run. `message_statistics` bars show the average; the full spread (median, std, min, max) is in `comparison.csv`.
- `comparison.csv`: one row per run, one column per metric (one per statistic for distributions).

## Pipeline

1. `data_loader.load_documents(paths)` expands folders and loads each file as a `Document(source, messages)`.
2. `processed_document.process_document(document)` runs every step in `preprocessing.py` once: `preclean` (Unicode/whitespace normalisation), `segment` (Stanza sentence splitting and tokenization), `to_words` (lowercase, drop punctuation-only tokens), then counts and stores the results in a `ProcessedDocument`.
3. `metric_calculator.calculate_metrics(processed_documents)` runs every registered metric and returns `{metric_name: result}`. Metrics read precomputed values from the processed documents instead of re-tokenizing.

## Structure

- `src/llmlinguistics/__main__.py`: command-line entry point.
- `src/llmlinguistics/data_loader.py`: turns files/folders into documents (extend for CSV, JSONL, ...).
- `src/llmlinguistics/preprocessing.py`: one function per preprocessing step. Stanza's English tokenizer model is downloaded on first run.
- `src/llmlinguistics/processed_document.py`: `ProcessedDocument` and `process_document`, which runs those steps once per document.
- `src/llmlinguistics/metric_calculator.py`: orchestrator that runs all metrics.
- `src/llmlinguistics/compare.py`: compares `metrics.json` results across runs.
- `src/llmlinguistics/plotting.py`: plots of results (the Zipf plot and the run comparison figures).
- `src/llmlinguistics/metrics/`: one module per metric, registered in the `METRICS` mapping in `metrics/__init__.py`.
- `tests/`: tests for the scaffold.

## Metrics

Each metric module in `metrics/` starts with a description of what it measures and how to read it. All metrics are dataset-level: a dataset (e.g. everything one model generated) is treated as one text by pooling the tokens of all its documents, so models can be compared directly. Undefined results (e.g. an empty dataset) are `NaN`.

| Name | What it measures |
| --- | --- |
| `word_count`, `type_count` | Total tokens; distinct tokens (vocabulary size). |
| `distinct_1`, `distinct_2`, `distinct_3` | Unique n-grams / total n-grams, within messages. `distinct_1` is the type-token ratio. Length-sensitive. |
| `guiraud_index` | Types / sqrt(tokens): a less length-sensitive TTR. |
| `mtld` | Average run of tokens before the running TTR drops to 0.72. Largely length-independent. |
| `normalized_shannon_entropy` | Entropy (bits) of the word frequency distribution / its maximum, log2(types). From 0 to 1: how evenly words are used, whatever the vocabulary size. |
| `hapax_ratio` | Types occurring exactly once / tokens. |
| `zipf_slope` | Slope of log(frequency) vs log(rank); about -1 for natural language. |
| `message_statistics` | Count/mean/median/std/min/max of words and characters per sentence and per message, and sentences per message. |

## Adding a metric

A metric is any function (or class with `__call__`) that takes a sequence of `ProcessedDocument`s and returns a result. Create a module in `metrics/`, then register it in `metrics/__init__.py`:

```python
from .my_metric import my_metric

METRICS: dict[str, Metric] = {"my_metric": my_metric}
```

## Tests

```powershell
python -m pytest
```
