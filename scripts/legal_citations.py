#!/usr/bin/env python3
"""Find statute articles that an answer cites although the source given with the question lacks them.

  python3 -m scripts.legal_citations output/<run>/answers.jsonl [...]

Prints counts only. A reported article is not always wrong in law, but the answer cannot have it from the
source, so a model that learns from such answers learns to make up article numbers. The reverse does not
hold either: an article that the source mentions can still be irrelevant to the question.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections.abc import Sequence

# Laws are not compared, because rulings shorten their names ("같은 법"). "3조 원" is an amount of money.
_ANSWER_ARTICLE = r"제\s*(\d+)\s*조(?:의\s*(\d+))?"
_SOURCE_ARTICLE = r"(\d+)\s*조(?:의\s*(\d+))?(?!\s*원)"


def _articles(pattern: str, text: str) -> set[str]:
    return {f"{number}의{branch}" if branch else number for number, branch in re.findall(pattern, text)}


def unsupported_articles(answer: str, source: str) -> set[str]:
    """Return the article numbers cited in the answer that the source does not mention."""
    return _articles(_ANSWER_ARTICLE, answer) - _articles(_SOURCE_ARTICLE, source)


def _count(rows: Sequence[dict[str, str]], field: str) -> dict[str, int]:
    return {
        "texts": len(rows),
        "citing": sum(bool(_articles(_ANSWER_ARTICLE, row[field])) for row in rows),
        "citing_unsupported": sum(bool(unsupported_articles(row[field], row["question"])) for row in rows),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Print the counts for the answers and the references of each file."""
    parser = argparse.ArgumentParser(prog="python3 -m scripts.legal_citations")
    parser.add_argument("answers", nargs="+", help="Files written by 'trainer.cli evaluate --answers'.")
    args = parser.parse_args(argv)
    report = {}
    for name in args.answers:
        rows = [
            json.loads(line) for line in pathlib.Path(name).read_text(encoding="utf-8").splitlines() if line
        ]
        report[name] = {field: _count(rows, field) for field in ("answer", "reference")}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
