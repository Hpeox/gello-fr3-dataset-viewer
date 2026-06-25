#!/usr/bin/env python3
"""Render one DatasetBuilder HDF5 demo as a static report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_viewer.renderer import render_demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, default=None)
    parser.add_argument("--sample-count", type=int, default=25)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = render_demo(
        args.input,
        args.output_dir,
        sample_count=args.sample_count,
        force=args.force,
        result_json=args.result_json,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
