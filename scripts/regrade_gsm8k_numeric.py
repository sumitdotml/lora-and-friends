#!/usr/bin/env python3
r"""Regrade the retained GSM8K predictions by numeric value.

The frozen scorer in ``run_gsm8k_eval.py`` compares answers as numbers only when
both sides parse as plain decimals, and as text otherwise. So ``70,000`` against
``70000``, ``\$460`` against ``460``, and ``2125`` against a reference written
``2,125`` are all scored wrong. This script leaves the retained predictions
untouched and counts how many answers equal the reference once formatting is
removed, one relaxation at a time.

Usage:
  uv run scripts/regrade_gsm8k_numeric.py
"""

import json
import re
from argparse import ArgumentParser
from decimal import Decimal
from pathlib import Path
from typing import Any


DEFAULT_RESULTS_DIR = Path("artifacts/results")
DEFAULT_OUTPUT = Path("artifacts/audits/gsm8k_numeric_regrade/regrade.json")
RUN_GLOBS = ("baseline-qwen3-8b-gsm8k-001", "checkpoint-*")

LEVELS = ("frozen", "separators", "currency", "percent_degree")
THOUSANDS = re.compile(r"-?\d{1,3}(,\d{3})+(\.\d+)?")
PLAIN_DECIMAL = re.compile(r"-?\d+(\.\d+)?")
REMOVED_FROM = {
    "currency": re.compile(r"\\\$|\$|€"),
    "percent_degree": re.compile(r"\\%|%|\^\\circ|\^\{\\circ\}"),
}


def to_number(text: str | None, level: str) -> Decimal | None:
    r"""Parses an answer as a number under one relaxation level.

    Args:
        text (str, optional): the boxed answer or the reference answer, as retained.
        level (str): one of ``LEVELS`` after ``"frozen"``. Each level includes the
            ones before it.

    Returns:
        Decimal or None: the value, or ``None`` when :attr:`text` is not a single
        number at this level.
    """
    if text is None:
        return None
    cleaned = text
    for name in LEVELS[: LEVELS.index(level) + 1]:
        if name in REMOVED_FROM:
            cleaned = REMOVED_FROM[name].sub("", cleaned)
    cleaned = cleaned.strip()
    if THOUSANDS.fullmatch(cleaned):
        cleaned = cleaned.replace(",", "")
    return Decimal(cleaned) if PLAIN_DECIMAL.fullmatch(cleaned) else None


def regrade_run(run_dir: Path) -> dict[str, Any]:
    r"""Counts the correct answers in one retained run at every level.

    Args:
        run_dir (Path): the directory holding ``summary.json`` and
            ``predictions.jsonl``.

    Returns:
        dict: the condition, seed, example count, correct count per level, and the
        benchmark indices that each level newly accepts.
    """
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    correct = {level: 0 for level in LEVELS}
    newly_accepted: dict[str, list[int]] = {level: [] for level in LEVELS[1:]}
    for row in rows:
        accepted = bool(row["correct"])
        correct["frozen"] += accepted
        for level in LEVELS[1:]:
            reference = to_number(row["reference_answer"], level)
            if not accepted and reference is not None:
                if to_number(row["extracted_answer"], level) == reference:
                    accepted = True
                    newly_accepted[level].append(row["benchmark_index"])
            correct[level] += accepted

    return {
        "run": run_dir.name,
        "condition": summary["condition"],
        "seed": summary["seed"],
        "examples": len(rows),
        "correct": correct,
        "newly_accepted": newly_accepted,
    }


def print_row(condition: str, seed: str, cells: list[str]) -> None:
    print(f"{condition:15s} {seed:>4s} " + " ".join(f"{cell:>16s}" for cell in cells))


def main() -> None:
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    run_dirs = [d for glob in RUN_GLOBS for d in sorted(args.results_dir.glob(glob))]
    runs = [regrade_run(run_dir) for run_dir in run_dirs]

    print_row("condition", "seed", list(LEVELS))
    for run in runs:
        counts = [run["correct"][level] for level in LEVELS]
        cells = [f"{n:5d} ({100 * n / run['examples']:.2f}%)" for n in counts]
        print_row(run["condition"], str(run["seed"]), cells)

    for condition in ("attention_only", "all_layer"):
        seeds = [run for run in runs if run["condition"] == condition]
        means = [
            sum(run["correct"][level] / run["examples"] for run in seeds) / len(seeds)
            for level in LEVELS
        ]
        print_row(condition, "mean", [f"{100 * mean:.2f}%" for mean in means])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"levels": LEVELS, "runs": runs}, indent=2) + "\n"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
