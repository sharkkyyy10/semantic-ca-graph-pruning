"""Command-line interface: ``scagp build | view | bench | export-demo``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from scagp import bench as bench_mod

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Semantic CA Graph Pruning.")


@app.command()
def bench(
    out: Annotated[Path, typer.Option(help="Where to write the MBB result file.")],
    quick: Annotated[bool, typer.Option("--quick/--full", help="Quick (CI) or full configuration.")] = True,
) -> None:
    """Run the benchmark and write an MBB result file."""
    mode = "--quick" if quick else "--full"
    bench_mod.run(quick=quick, out=out, command=f"scagp bench {mode} --out {out.as_posix()}")
    typer.echo(f"wrote {out}")


@app.command()
def version() -> None:
    """Print the package version."""
    from scagp import __version__

    typer.echo(__version__)
