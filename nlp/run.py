"""Phase 5 NLP Pipeline Runner.

Runs all 9 stages in dependency order (or a single stage via ``--stage``),
writes an evaluation summary to ``docs/eval/summary.json``, and prints
table counts.

CLI::
    python -m nlp.run --all
    python -m nlp.run --stage preprocess
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nlp.absa import run_absa
from nlp.aspects import run_aspects
from nlp.export import export
from nlp.ngrams import run_ngrams
from nlp.opinions import run_opinions
from nlp.preprocess import run_preprocess
from nlp.segments import run_segments
from nlp.similarity import run_similarity
from nlp.themes import run_themes

STAGES = (
    "preprocess",
    "ngrams",
    "aspects",
    "absa",
    "opinions",
    "segments",
    "themes",
    "similarity",
    "export",
)


def run_stage(stage: str) -> Any:
    if stage == "preprocess":
        return run_preprocess()
    if stage == "ngrams":
        return run_ngrams()
    if stage == "aspects":
        return run_aspects()
    if stage == "absa":
        return run_absa()
    if stage == "opinions":
        return run_opinions()
    if stage == "segments":
        return run_segments()
    if stage == "themes":
        return run_themes()
    if stage == "similarity":
        return run_similarity()
    if stage == "export":
        return str(export())
    raise ValueError(f"Unknown stage: {stage!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Pakistani Film & TV NLP pipeline")
    ap.add_argument("--all", action="store_true", help="Run all 9 stages in order")
    ap.add_argument("--stage", choices=STAGES, help="Run a single stage")
    args = ap.parse_args()

    if not args.all and not args.stage:
        ap.error("Specify --all or --stage <name>")

    to_run = STAGES if args.all else (args.stage,)
    results: dict[str, Any] = {}
    for st in to_run:
        print(f"\n=== Running stage: {st} ===")
        results[st] = run_stage(st)

    if args.all:
        eval_dir = Path("docs/eval")
        eval_dir.mkdir(parents=True, exist_ok=True)
        summary_path = eval_dir / "summary.json"
        summary_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        print(f"\nPipeline complete! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
