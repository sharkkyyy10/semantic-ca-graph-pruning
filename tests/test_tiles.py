import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scagp.archive import (
    ENTRY,
    HEADER,
    LOCATOR_LEVEL,
    TRAILER,
    Archive,
    ArchiveError,
    strip_refs,
    write_archive,
)
from scagp.budget import Cutter, _State
from scagp.datasets import make_world
from scagp.demo import export, pack_circles
from scagp.eval import byte_model
from scagp.hierarchy import build_hierarchy
from scagp.tiles import ancestor_chain, build_records, canonical_elements, family, key_of


@lru_cache(maxsize=1)
def cutter() -> Cutter:
    return Cutter(build_hierarchy(make_world(300, 10, seed=5).kg))


def write(tmp: Path) -> Path:
    path = tmp / "h.kgt"
    write_archive(path, cutter(), label="test")
    return path


def test_struct_sizes_match_the_spec() -> None:
    assert (HEADER.size, ENTRY.size, TRAILER.size) == (32, 33, 64)


def test_writer_and_reader_round_trip(tmp_path: Path) -> None:
    path = write(tmp_path)
    arc = Archive.open(path)
    assert arc.data[:4] == b"KGT1"
    assert strip_refs(arc.records()) == build_records(cutter())
    meta = arc.meta()
    assert meta["levels"] == [lv.k for lv in cutter().hier.levels]
    assert meta["versions"] == [{"version": 1, "label": "test", "trailer": None}]
    for leaf in (0, 63, 64, 299):
        assert arc.locate(leaf) == ancestor_chain(cutter().hier, 0, leaf)
    # every bundle and page is listed in the directory, with the reference its parent record holds
    directory = arc.directory()
    for key, rec in arc.records().items():
        if "b" in rec:
            assert directory[key].ref() == rec["b"]
    pages = [e.ref() for k, e in sorted(directory.items()) if k[0] == LOCATOR_LEVEL]
    assert pages == meta["loc"]


def test_bundles_hold_exactly_the_children(tmp_path: Path) -> None:
    arc = Archive.open(write(tmp_path))
    records = arc.records()
    for parent, kids in family(cutter()).items():
        bundle = arc.block(records[parent]["b"])
        assert [(k["l"], k["c"]) for k in bundle["kids"]] == kids


def test_a_tampered_bundle_fails_its_hash(tmp_path: Path) -> None:
    path = write(tmp_path)
    arc = Archive.open(path)
    rec = next(r for r in arc.meta()["top"] if "b" in r)
    data = bytearray(path.read_bytes())
    data[rec["b"][0] + 5] ^= 0x01
    bad = Archive.from_bytes(bytes(data))
    with pytest.raises(ArchiveError, match="failed its hash"):
        bad.block(rec["b"])
    with pytest.raises(ArchiveError):
        bad.records()


def test_a_tampered_meta_or_truncated_file_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path)
    arc = Archive.open(path)
    data = bytearray(path.read_bytes())
    t = arc.trailer()
    data[t.meta_offset + 3] ^= 0x10
    with pytest.raises(ArchiveError, match="meta failed"):
        Archive.from_bytes(bytes(data)).meta()
    with pytest.raises(ArchiveError):
        Archive.from_bytes(path.read_bytes()[:-10])
    with pytest.raises(ArchiveError, match="not a KGT1"):
        Archive.from_bytes(b"XXXX" + path.read_bytes()[4:])


def frontier_weights_from_records(
    records: dict[tuple[int, int], dict], frontier: list[tuple[int, int]]
) -> dict:  # type: ignore[type-arg]
    """The client's rule (see site/src/cut.ts): read each pair from the finer element's record."""
    index: dict[tuple[int, int], int] = {}
    for i, key in enumerate(frontier):
        rec = records[key]
        for lvl in range(rec["l"], rec["u"] + 1):
            index[(lvl, rec["c"])] = i
    weights: dict[tuple[int, int], int] = {}
    for ia, key in enumerate(frontier):
        a = records[key]
        for x, w, chain in a["e"]:
            ib = index.get((a["l"], x))
            for j, cid in enumerate(chain):
                if ib is not None:
                    break
                ib = index.get((a["l"] + 1 + j, cid))
            if ib is None or ib == ia:
                continue
            b = records[frontier[ib]]
            if a["l"] < b["l"] or (a["l"] == b["l"] and a["c"] < b["c"]):
                pair = (min(ia, ib), max(ia, ib))
                weights[pair] = weights.get(pair, 0) + w
    return weights


@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=10_000), min_size=0, max_size=40))
def test_records_rebuild_the_exact_frontier_graph(picks: list[int]) -> None:
    cut = cutter()
    records = build_records(cut)
    st_ = cut._start()
    for p in picks:
        expandable = [i for i, e in enumerate(st_.frontier) if e[0] > 0]
        if not expandable:
            break
        cut._expand(st_, expandable[p % len(expandable)])
    exact = cut.frontier_graph(st_).tocoo()
    want = {
        (int(i), int(j)): int(v) for i, j, v in zip(exact.row, exact.col, exact.data, strict=True) if i < j
    }
    keys = [key_of(cut.hier, e) for e in st_.frontier]
    assert frontier_weights_from_records(records, keys) == want
    assert isinstance(st_, _State)


def test_partial_chains_are_shorter_than_full_chains() -> None:
    records = build_records(cutter())
    full = sum(len(ancestor_chain(cutter().hier, 0, 0)) for _ in range(1))
    lengths = [len(chain) for r in records.values() for _, _, chain in r["e"]]
    assert lengths and np.mean(lengths) < full


def test_byte_model_counts_meta_bundles_and_pages(tmp_path: Path) -> None:
    cut = cutter()
    model = byte_model(cut)
    plain = tmp_path / "plain.kgt"
    write_archive(plain, cut)
    assert model.total == plain.stat().st_size
    ctx = cut.mixed([7], [256])[256]
    cost = model.cost(cut, ctx.expanded, [7])
    keys = {key_of(cut.hier, e) for e in ctx.expanded}
    assert cost == model.base + sum(model.bundles[k] for k in keys) + model.pages[0]
    assert model.cost(cut, [], []) == model.base
    assert len(canonical_elements(cut)) >= cut.hier.kg.n


def test_export_demo_writes_levels_archive_and_golden(tmp_path: Path) -> None:
    out = tmp_path / "data" / "hierarchy.json"
    golden = tmp_path / "golden.json"
    doc = export(out, entities=150, golden_out=golden)
    assert (tmp_path / "data" / "hierarchy.kgt").exists()
    saved = json.loads(out.read_text())
    # the level view shows the newest of three versions: 150 entities, then 5 newcomers per later version
    assert [v["entities"] for v in saved["versions"]] == [150, 155, 160]
    assert saved["levels"][0]["k"] == 160 and len(saved["names"]) == 160
    assert [t.version for t in Archive.open(tmp_path / "data" / "hierarchy.kgt").trailers] == [1, 2, 3]
    for li, lv in enumerate(saved["levels"]):
        assert len(lv["x"]) == len(lv["y"]) == len(lv["r"]) == len(lv["lines"]) == lv["k"]
        assert all(0.0 <= v <= 1.0 for v in lv["x"] + lv["y"])
        if li + 1 < len(saved["levels"]):
            assert all(0 <= p < saved["levels"][li + 1]["k"] for p in lv["parent"])
    cases = json.loads(golden.read_text())
    assert cases and all(c["tokens"] <= c["budget"] for c in cases)
    assert doc["archive"] == "hierarchy.kgt"


@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(min_value=0.5, max_value=20.0), min_size=1, max_size=10))
def test_packed_circles_never_overlap(radii: list[float]) -> None:
    centres, enclose = pack_circles(radii)
    for i in range(len(radii)):
        assert math.hypot(*centres[i]) + radii[i] <= enclose + 1e-9
        for j in range(i + 1, len(radii)):
            d = math.hypot(centres[i][0] - centres[j][0], centres[i][1] - centres[j][1])
            assert d >= radii[i] + radii[j] - 1e-6
