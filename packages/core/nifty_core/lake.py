"""Medallion data lake on local disk: bronze (raw, immutable) -> silver -> gold."""

from __future__ import annotations

import hashlib
import json
import stat
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nifty_core.config import settings


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_bronze(
    source: str, dataset: str, name: str, payload: bytes, ext: str, root: Path | None = None
) -> tuple[Path, str]:
    """Store a raw payload exactly as received, plus its sha256. Files are made read-only."""
    root = root or settings.lake_root
    ingest_date = datetime.now(UTC).strftime("%Y-%m-%d")
    folder = root / "bronze" / f"source={source}" / f"dataset={dataset}" / f"ingest_date={ingest_date}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.{ext}"
    digest = sha256_bytes(payload)
    for p in (path, path.with_suffix(path.suffix + ".sha256")):
        if p.exists():
            p.chmod(stat.S_IWUSR | stat.S_IRUSR)
    path.write_bytes(payload)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n")
    for p in (path, path.with_suffix(path.suffix + ".sha256")):
        p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return path, digest


def table_path(layer: str, name: str, root: Path | None = None) -> Path:
    root = root or settings.lake_root
    return root / layer / f"{name}.parquet"


def write_table(df: pd.DataFrame, layer: str, name: str, root: Path | None = None) -> Path:
    path = table_path(layer, name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_table(layer: str, name: str, root: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(table_path(layer, name, root))


def write_manifest(entries: dict, root: Path | None = None) -> Path:
    root = root or settings.lake_root
    path = root / "gold" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, default=str))
    return path
