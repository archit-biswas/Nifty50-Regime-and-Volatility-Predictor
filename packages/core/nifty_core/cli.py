"""Command line: `nifty data ingest|build|all`."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from datetime import date, datetime

import typer

from nifty_core import pipeline
from nifty_core.sources.niftyindices import NIFTY_BASE_DATE

app = typer.Typer(no_args_is_help=True, help="Nifty 50 regime platform")
data = typer.Typer(no_args_is_help=True, help="Dataset pipeline (P0)")
app.add_typer(data, name="data")


def _d(s: str | None, default: date) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date() if s else default


@data.command()
def ingest(
    source: str = typer.Option("all", help="all | nse | yahoo"),
    start: str = typer.Option(None, help="YYYY-MM-DD (default: Nifty base date 1995-11-03)"),
    end: str = typer.Option(None, help="YYYY-MM-DD (default: today)"),
    refresh: bool = typer.Option(False, help="Re-download cached past years"),
) -> dict:
    files: dict = {}
    if source in ("all", "nse"):
        files |= pipeline.ingest_niftyindices(_d(start, NIFTY_BASE_DATE), _d(end, date.today()),
                                              refresh=refresh)
    if source in ("all", "yahoo"):
        files |= pipeline.ingest_yahoo()
    return files


@data.command()
def build() -> None:
    pipeline.build_gold()


@data.command(name="all")
def run_all(refresh: bool = typer.Option(False)) -> None:
    files = ingest(source="all", start=None, end=None, refresh=refresh)
    pipeline.build_gold(files)


@app.command()
def run(lstm: bool = typer.Option(True, help="Include the LSTM model (slower)")) -> None:
    """Features -> regimes -> volatility -> risk -> backtests -> results report."""
    from nifty_core import flow

    flow.run(with_lstm=lstm)


if __name__ == "__main__":
    app()
