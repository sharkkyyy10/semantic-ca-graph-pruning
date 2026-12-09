from functools import lru_cache
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scagp.archive import Archive, ArchiveError, strip_refs
from scagp.budget import Cutter
from scagp.cli import app
from scagp.datasets import make_world
from scagp.graph import KG
from scagp.hierarchy import Hierarchy, build_hierarchy
from scagp.tiles import build_records
from scagp.versions import append, evolve, find_entity, history, moonshot_enabled


@lru_cache(maxsize=1)
def graphs() -> tuple[KG, KG, Hierarchy, Hierarchy]:
    old = make_world(240, 1, seed=4).kg
    new = evolve(old, new_people=3, moves=4, seed=9)
    return old, new, build_hierarchy(old), build_hierarchy(new)


def two_versions(tmp: Path) -> Path:
    _, _, h1, h2 = graphs()
    path = tmp / "v.kgt"
    append(path, h1, "before")
    append(path, h2, "after")
    return path


def test_evolve_keeps_every_existing_entity_and_appends_newcomers() -> None:
    old, new, _, _ = graphs()
    assert new.ids[: old.n] == old.ids
    assert new.names[: old.n] == old.names
    assert new.n == old.n + 3
    assert set(new.facts) != set(old.facts)


def test_appending_an_unchanged_graph_adds_no_blocks(tmp_path: Path) -> None:
    _, _, h1, _ = graphs()
    path = tmp_path / "same.kgt"
    first = append(path, h1, "one")
    second = append(path, h1, "two")
    assert first.new_blocks == first.blocks
    assert second.new_blocks == 0
    # only a meta block, a directory and a trailer
    assert second.bytes_added == second.meta_length + 33 * second.blocks + 64
    arc = Archive.open(path)
    assert arc.records(1) == arc.records(2)


def test_as_of_returns_exactly_the_earlier_version(tmp_path: Path) -> None:
    _, _, h1, h2 = graphs()
    arc = Archive.open(two_versions(tmp_path))
    assert [t.version for t in arc.trailers] == [1, 2]
    assert strip_refs(arc.records(1)) == build_records(Cutter(h1))
    assert strip_refs(arc.records(2)) == build_records(Cutter(h2))
    assert strip_refs(arc.records()) == strip_refs(arc.records(2))
    assert arc.meta(1)["label"] == "before" and arc.meta()["label"] == "after"
    versions = arc.meta()["versions"]
    assert versions[0]["trailer"] == arc.trailers[0].offset and versions[1]["trailer"] is None
    with pytest.raises(ArchiveError):
        arc.records(3)


def test_a_tampered_old_block_fails_its_hash(tmp_path: Path) -> None:
    path = two_versions(tmp_path)
    arc = Archive.open(path)
    old_only = {e.offset for e in arc.directory(1).values()} - {e.offset for e in arc.directory(2).values()}
    assert old_only, "the edit must leave blocks that only version 1 uses"
    data = bytearray(path.read_bytes())
    data[min(old_only) + 9] ^= 0x40
    bad = Archive.from_bytes(bytes(data))
    with pytest.raises(ArchiveError, match="failed its hash"):
        bad.records(1)


def test_history_follows_one_entity_across_versions(tmp_path: Path) -> None:
    arc = Archive.open(two_versions(tmp_path))
    old, new, _, _ = graphs()
    snaps = history(arc, 5)
    assert [s.version for s in snaps] == [1, 2]
    assert all(s.path and s.path[0].startswith("S1.") for s in snaps)
    assert find_entity(arc, new.names[5]) == 5
    assert find_entity(arc, "7") == 7
    assert find_entity(arc, "no such entity") is None
    newcomer = new.n - 1
    assert [s.version for s in history(arc, newcomer)] == [2]
    assert old.n <= newcomer


def test_cli_surfaces_time_travel_unless_switched_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new, _, _ = graphs()
    for i, kg in enumerate((old, new)):
        kg.save(tmp_path / f"g{i}.json")
    runner = CliRunner()
    for i in range(2):
        res = runner.invoke(
            app, ["append", str(tmp_path / f"g{i}.json"), "--archive", str(tmp_path / "a.kgt")]
        )
        assert res.exit_code == 0, res.output
    assert "version 2:" in res.output
    res = runner.invoke(app, ["history", new.names[3], "--archive", str(tmp_path / "a.kgt")])
    assert res.exit_code == 0 and "version 1" in res.output and "version 2" in res.output
    assert moonshot_enabled()
    monkeypatch.setenv("MOONSHOT", "0")
    assert not moonshot_enabled()


def test_the_chain_ablation_only_empties_chains(tmp_path: Path) -> None:
    from scagp.archive import append_version

    _, _, h1, _ = graphs()
    path = tmp_path / "nochain.kgt"
    append_version(path, Cutter(h1), "x", strip_chains=True)
    records = Archive.open(path).records()
    full = build_records(Cutter(h1))
    assert all(chain == [] for r in records.values() for _, _, chain in r["e"])
    assert {k: [e[:2] for e in r["e"]] for k, r in strip_refs(records).items()} == {
        k: [e[:2] for e in r["e"]] for k, r in full.items()
    }
