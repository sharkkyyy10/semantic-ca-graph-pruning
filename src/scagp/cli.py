"""Command-line interface: ``scagp build | view | bench | export-demo``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from scagp import bench as bench_mod
from scagp.budget import Cutter, find_entities
from scagp.graph import KG
from scagp.hierarchy import Hierarchy, build_hierarchy

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Semantic CA Graph Pruning.")


@app.command()
def build(
    graph: Annotated[Path, typer.Argument(help="Graph JSON (nodes with id/name/type, edges with s/o/rel).")],
    out: Annotated[Path, typer.Option(help="Where to write the hierarchy (pickle).")],
    fanout: Annotated[int, typer.Option(help="Most members a super-node takes per level.")] = 8,
) -> None:
    """Coarsen a graph into a hierarchy of levels."""
    kg = KG.load(graph)
    hier = build_hierarchy(kg, fanout=fanout)
    hier.save(out)
    sizes = " -> ".join(str(lv.k) for lv in hier.levels)
    typer.echo(f"{kg.n} entities, {len(kg.facts)} facts; levels: {sizes}; wrote {out}")


@app.command()
def view(
    hierarchy: Annotated[Path, typer.Argument(help="Hierarchy written by `scagp build`.")],
    budget: Annotated[int, typer.Option(help="Token budget.")] = 400,
    query: Annotated[str, typer.Option(help="Question text; named entities get full detail.")] = "",
) -> None:
    """Print the graph as YAML at a token budget (a mixed cut when a query names entities)."""
    hier = Hierarchy.load(hierarchy)
    cutter = Cutter(hier)
    entities = find_entities(hier, query) if query else []
    if query and not entities:
        typer.echo("# no entity of the graph is named in the query; showing the uniform view", err=True)
    ctx = cutter.mixed(entities, [budget])[budget] if entities else cutter.uniform(budget)
    typer.echo(ctx.text, nl=False)
    typer.echo(f"# {ctx.tokens} / {budget} tokens, {len(ctx.shown)} lines", err=True)


@app.command()
def world(
    out: Annotated[Path, typer.Option(help="Folder for graph.json and questions.json.")],
    entities: Annotated[int, typer.Option(help="Number of entities.")] = 600,
    questions: Annotated[int, typer.Option(help="Number of questions.")] = 200,
    seed: Annotated[int, typer.Option(help="Seed.")] = 7,
) -> None:
    """Write a seeded synthetic knowledge world."""
    from scagp.datasets import make_world, world_summary

    w = make_world(entities, questions, seed)
    w.save(out)
    typer.echo(f"{world_summary(w)} -> {out}")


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
def scale(
    out: Annotated[Path, typer.Option(help="Where to write the scaling result.")],
) -> None:
    """Measure bytes downloaded by a tile client against the whole graph, for growing worlds."""
    doc = bench_mod.scaling(out, command=f"scagp scale --out {out.as_posix()}")
    for row in doc["rows"]:
        typer.echo(
            f"{row['entities']:>6} entities: graph {row['graph_json_gzip']:,} B, tiles {row['mean_bytes']}"
        )


@app.command("export-demo")
def export_demo(
    out: Annotated[Path, typer.Option(help="Where to write hierarchy.json for the site.")],
    golden: Annotated[
        Path | None, typer.Option(help="Also write reference cuts for the site's unit tests here.")
    ] = None,
) -> None:
    """Export the 600-entity demo graph: all levels with a layout each, plus its tile archive."""
    from scagp.demo import export

    doc = export(out, golden_out=golden)
    sizes = " -> ".join(str(lv["k"]) for lv in doc["levels"])
    typer.echo(f"levels {sizes}; wrote {out} and {out.with_name(doc['archive'])}")


def _moonshot_hidden() -> bool:
    from scagp.versions import moonshot_enabled

    return not moonshot_enabled()


@app.command(hidden=_moonshot_hidden())
def append(
    graph: Annotated[Path, typer.Argument(help="Graph JSON of the new state.")],
    archive: Annotated[Path, typer.Option(help="The .kgt archive to append to (created when missing).")],
    label: Annotated[str, typer.Option(help="A label for this version.")] = "",
) -> None:
    """Append a new version of a graph to a tile archive; unchanged blocks are shared."""
    from scagp.versions import append as append_version

    res = append_version(archive, build_hierarchy(KG.load(graph)), label)
    typer.echo(
        f"version {res.version}: {res.new_blocks} new of {res.blocks} blocks, "
        f"+{res.bytes_added:,} bytes, archive {res.size:,} bytes"
    )


@app.command(hidden=_moonshot_hidden())
def history(
    entity: Annotated[str, typer.Argument(help="Entity index, or its exact name.")],
    archive: Annotated[Path, typer.Option(help="The .kgt archive.")],
) -> None:
    """Show how an entity's super-nodes, summary and neighbours change across the archive's versions."""
    from scagp.archive import Archive
    from scagp.versions import find_entity
    from scagp.versions import history as entity_history

    arc = Archive.open(archive)
    idx = find_entity(arc, entity)
    if idx is None:
        typer.echo(f"no entity {entity!r} in {archive}", err=True)
        raise typer.Exit(1)
    for snap in entity_history(arc, idx):
        typer.echo(f"version {snap.version} ({snap.label})")
        typer.echo(f"  path: {' < '.join(snap.path[:4])}{' < ...' if len(snap.path) > 4 else ''}")
        typer.echo(f"  super-node: {snap.summary}")
        typer.echo(f"  facts: {'; '.join(snap.neighbours)}")


@app.command(hidden=_moonshot_hidden())
def churn(
    out: Annotated[Path, typer.Option(help="Where to write the archive-growth result.")],
) -> None:
    """Measure how much a small edit to the graph adds to a versioned tile archive."""
    from scagp.versions import churn_study

    doc = churn_study(out, command=f"scagp churn --out {out.as_posix()}")
    for row in doc["rows"]:
        typer.echo(
            f"moves {row['moves']:>2}, joins {row['joins']:>2}, {row['hierarchy']:<18} "
            f"{row['new_blocks']:>5}/{row['blocks']:<5} new blocks, growth {row['growth']:.3f}"
        )


@app.command()
def version() -> None:
    """Print the package version."""
    from scagp import __version__

    typer.echo(__version__)
