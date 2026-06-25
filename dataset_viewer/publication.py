"""Atomic report publication and JSON helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any


def signature(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def create_staging_dir(final_dir: Path) -> Path:
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = final_dir.with_name(
        f".{final_dir.name}.staging.{os.getpid()}.{uuid.uuid4().hex}"
    )
    staging.mkdir()
    return staging


def publish_directory(staging: Path, final_dir: Path) -> None:
    backup = final_dir.with_name(
        f".{final_dir.name}.backup.{os.getpid()}.{uuid.uuid4().hex}"
    )
    moved_old = False
    try:
        if final_dir.exists():
            os.replace(final_dir, backup)
            moved_old = True
        os.replace(staging, final_dir)
    except Exception:
        if moved_old and backup.exists() and not final_dir.exists():
            os.replace(backup, final_dir)
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def assets_complete(output_dir: Path, assets: list[str]) -> bool:
    return all((output_dir / asset).is_file() for asset in assets)
