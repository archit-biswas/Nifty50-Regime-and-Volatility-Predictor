"""Cross-source reconciliation: primary (official) vs validation source.

Rules (see system design section 5):
  * Primary always wins. Validation never silently fills or overwrites primary values.
  * |diff| <= ok_tol                    -> OK
  * ok_tol < |diff| <= quarantine_tol   -> BREAK_RESOLVED (primary kept, break logged)
  * |diff| > quarantine_tol             -> QUARANTINE (needs review)
  * Primary row with no validation row  -> UNVALIDATED
  * Validation row with no primary row  -> reported as MISSING_PRIMARY, not added to canonical
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nifty_core.config import settings

FIELDS = ["open", "high", "low", "close"]


@dataclass
class ReconResult:
    canonical: pd.DataFrame  # primary rows + recon_status
    breaks: pd.DataFrame  # one row per (date, field) above ok_tol
    missing_primary: pd.DataFrame  # dates only in validation source
    summary: dict


def reconcile(
    primary: pd.DataFrame,
    validation: pd.DataFrame,
    ok_tol: float | None = None,
    quarantine_tol: float | None = None,
    primary_name: str = "niftyindices",
    validation_name: str = "yahoo",
) -> ReconResult:
    ok_tol = settings.recon_ok_tol if ok_tol is None else ok_tol
    quarantine_tol = settings.recon_quarantine_tol if quarantine_tol is None else quarantine_tol

    m = primary.merge(validation, on="trade_date", how="outer", suffixes=("_p", "_v"),
                      indicator=True).sort_values("trade_date", ignore_index=True)
    both = m["_merge"] == "both"

    rel = {}
    for f in FIELDS:
        p, v = m[f"{f}_p"], m[f"{f}_v"]
        rel[f] = ((p - v).abs() / p).where(both & p.notna() & v.notna())
    rel_df = pd.DataFrame(rel)
    max_rel = rel_df.max(axis=1, skipna=True)

    status = np.select(
        [
            m["_merge"] == "left_only",
            both & (max_rel > quarantine_tol),
            both & (max_rel > ok_tol),
            both,
        ],
        ["UNVALIDATED", "QUARANTINE", "BREAK_RESOLVED", "OK"],
        default="MISSING_PRIMARY",
    )
    m["recon_status"] = status
    m["max_rel_diff"] = max_rel

    canonical = m.loc[m["_merge"] != "right_only",
                      ["trade_date", *[f"{f}_p" for f in FIELDS], "recon_status", "max_rel_diff"]]
    canonical = canonical.rename(columns={f"{f}_p": f for f in FIELDS}).reset_index(drop=True)
    canonical["primary_source"] = primary_name

    brk = []
    for f in FIELDS:
        sel = rel_df[f] > ok_tol
        if sel.any():
            brk.append(pd.DataFrame({
                "trade_date": m.loc[sel, "trade_date"].values,
                "field": f,
                f"value_{primary_name}": m.loc[sel, f"{f}_p"].values,
                f"value_{validation_name}": m.loc[sel, f"{f}_v"].values,
                "rel_diff": rel_df.loc[sel, f].values,
            }))
    breaks = (pd.concat(brk, ignore_index=True).sort_values(["trade_date", "field"], ignore_index=True)
              if brk else pd.DataFrame(columns=["trade_date", "field", "rel_diff"]))
    breaks["severity"] = np.where(breaks["rel_diff"] > quarantine_tol, "quarantine", "break")

    missing_primary = m.loc[m["_merge"] == "right_only", ["trade_date", *[f"{f}_v" for f in FIELDS]]]
    missing_primary = missing_primary.rename(columns={f"{f}_v": f for f in FIELDS}).reset_index(drop=True)

    overlap = m.loc[both]
    close_rel = rel_df.loc[both, "close"].dropna()
    summary = {
        "primary_rows": len(primary),
        "validation_rows": len(validation),
        "overlap_start": str(overlap["trade_date"].min().date()) if len(overlap) else None,
        "overlap_end": str(overlap["trade_date"].max().date()) if len(overlap) else None,
        "overlap_rows": int(both.sum()),
        "status_counts": pd.Series(status).value_counts().to_dict(),
        "close_rel_diff": {
            "mean": float(close_rel.mean()) if len(close_rel) else None,
            "p99": float(close_rel.quantile(0.99)) if len(close_rel) else None,
            "max": float(close_rel.max()) if len(close_rel) else None,
            "share_exact_2dp": float((close_rel < 1e-6).mean()) if len(close_rel) else None,
        },
        "missing_in_validation_within_overlap": int(
            ((m["_merge"] == "left_only")
             & (m["trade_date"] >= overlap["trade_date"].min())
             & (m["trade_date"] <= overlap["trade_date"].max())).sum()
        ) if len(overlap) else 0,
        "missing_in_primary": len(missing_primary),
    }
    return ReconResult(canonical, breaks, missing_primary, summary)
