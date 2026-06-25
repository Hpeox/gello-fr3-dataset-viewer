"""Build the top-level static report browser."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .publication import write_json_atomic


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_ROOT = PACKAGE_ROOT / "templates"
STATIC_ROOT = PACKAGE_ROOT / "static"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_results(results_dir: Path) -> list[dict[str, Any]]:
    results = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            record = _read_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            record = {
                "status": "failed",
                "demo_id": path.stem,
                "input_path": "",
                "output_dir": "",
                "error": f"invalid result JSON {path}: {exc}",
            }
        else:
            required = {"status", "demo_id", "input_path", "output_dir"}
            if not required.issubset(record):
                continue
        results.append(record)
    return results


def _scan_manifests(output_root: Path) -> list[dict[str, Any]]:
    records = []
    demos_root = output_root / "demos"
    if not demos_root.exists():
        return records
    for path in sorted(demos_root.rglob("manifest.json")):
        try:
            manifest = _read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        records.append(
            {
                "status": manifest.get("status", "failed"),
                "demo_id": manifest.get("demo_id", path.parent.name),
                "input_path": (manifest.get("source") or {}).get("path", ""),
                "output_dir": path.parent.as_posix(),
                "manifest_path": path.as_posix(),
            }
        )
    return records


def build_index(output_root: Path, results_dir: Path | None = None) -> dict[str, Any]:
    root = output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    static_dir = root / "static"
    static_dir.mkdir(exist_ok=True)
    for name in ("index.css", "index.js"):
        shutil.copyfile(STATIC_ROOT / name, static_dir / name)

    records = (
        _load_results(results_dir.resolve())
        if results_dir is not None
        else _scan_manifests(root)
    )
    items = []
    counts = {"success": 0, "unchanged": 0, "failed": 0}
    for record in records:
        output_dir_text = str(record.get("output_dir") or "")
        manifest: dict[str, Any] = {}
        if output_dir_text:
            manifest_path = Path(output_dir_text) / "manifest.json"
            try:
                manifest = _read_json(manifest_path)
            except (OSError, json.JSONDecodeError):
                pass
        status = str(record.get("status") or manifest.get("status") or "failed")
        if status not in counts:
            status = "failed"
        counts[status] += 1
        attrs = manifest.get("attrs") or {}
        report_path = ""
        if output_dir_text:
            report_path = os.path.relpath(
                Path(output_dir_text) / "index.html",
                root,
            )
        items.append(
            {
                "demo_id": str(
                    record.get("demo_id")
                    or manifest.get("demo_id")
                    or Path(output_dir_text).name
                ),
                "status": status,
                "input_path": str(record.get("input_path") or ""),
                "report_path": Path(report_path).as_posix() if report_path else "",
                "task_name": attrs.get("task_name", ""),
                "language_instruction": attrs.get("language_instruction", ""),
                "total_steps": attrs.get("total_steps", ""),
                "nominal_hz": attrs.get("nominal_hz", ""),
                "success": attrs.get("success", ""),
                "error": str(
                    record.get("error")
                    or "; ".join(manifest.get("errors") or [])
                ),
            }
        )
    items.sort(key=lambda item: (item["demo_id"], item["input_path"]))

    environment = Environment(
        loader=FileSystemLoader(TEMPLATE_ROOT),
        autoescape=select_autoescape(("html", "xml")),
    )
    html = environment.get_template("index.html.j2").render(
        items=items,
        counts=counts,
    )
    (root / "index.html").write_text(html, encoding="utf-8")
    summary = {
        "status": "failed" if counts["failed"] else "success",
        "output_root": root.as_posix(),
        "item_count": len(items),
        "counts": counts,
        "items": items,
    }
    write_json_atomic(root / "index_manifest.json", summary)
    return summary
