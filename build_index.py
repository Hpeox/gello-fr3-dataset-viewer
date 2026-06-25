#!/usr/bin/env python3
"""Build the top-level static DatasetViewer index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_viewer.indexing import build_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_index(args.output_root, args.results_dir)
    print(json.dumps(summary["counts"], ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
