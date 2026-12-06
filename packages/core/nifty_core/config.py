"""Runtime configuration (paths, tolerances)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _project_root() -> Path:
    return Path(os.environ.get("NIFTY_PROJECT_ROOT", Path.cwd()))


@dataclass(frozen=True)
class Settings:
    project_root: Path = field(default_factory=_project_root)

    @property
    def lake_root(self) -> Path:
        return Path(os.environ.get("NIFTY_LAKE_ROOT", self.project_root / "data" / "lake"))

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports" / "data_quality"

    # Reconciliation tolerances on |primary - validation| / primary
    recon_ok_tol: float = 0.0005  # <= 0.05%  -> OK
    recon_quarantine_tol: float = 0.01  # > 1%  -> QUARANTINE
    # |log return| above this is physically implausible for the index
    # (beyond NSE's top market-wide circuit-breaker band of 20%)
    max_abs_log_return: float = 0.20
    # India VIX routinely moves >20% in a day; only flag truly absurd jumps (>100% log move)
    vix_max_abs_log_return: float = 1.0


settings = Settings()
