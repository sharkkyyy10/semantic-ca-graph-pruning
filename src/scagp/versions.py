"""Time-travel tiles: one append-only archive holding every version of an evolving graph.

Each build appends only the blocks that changed (blocks are content-addressed, so an unchanged bundle is
shared with every earlier version) plus a new meta block, directory and trailer. A reader asks for
``as_of=<version>`` and gets exactly that version's records by range request.

``history`` follows one entity through the versions: its super-node at every level, the summary of its
level-1 super-node, and its neighbours. ``churn`` measures how many bytes an edit adds, which is where a
deterministic, locally updated hierarchy can differ from a global optimiser such as Leiden.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scagp.archive import AppendResult, Archive, append_version
from scagp.budget import Cutter
from scagp.datasets import COMPANY, PERSON, World
from scagp.graph import KG
from scagp.hierarchy import Hierarchy
from scagp.rand import rng


def moonshot_enabled() -> bool:
    """Time travel is surfaced by default; ``MOONSHOT=0`` hides it from the CLI and the site build."""
    return os.environ.get("MOONSHOT", "1") != "0"


def append(path: Path, hier: Hierarchy, label: str = "") -> AppendResult:
    """Append ``hier`` as the archive's next version (creating the archive when needed)."""
    return append_version(path, Cutter(hier), label)


def evolve(kg: KG, *, new_people: int, moves: int, seed: int) -> KG:
    """A later state of ``kg``: some people change employer and new people join (appended, so every existing
    entity keeps its index and id)."""
    gen = rng(seed)
    ids, names, types = list(kg.ids), list(kg.names), list(kg.types)
    facts = [(f.s, f.o, f.rel) for f in kg.facts]
    people = [i for i, t in enumerate(types) if t == PERSON]
    companies = [i for i, t in enumerate(types) if t == COMPANY]
    for _ in range(moves):
        p = people[int(gen.integers(len(people)))]
        facts = [f for f in facts if not (f[0] == p and f[2] == "works_at")]
        facts.append((p, companies[int(gen.integers(len(companies)))], "works_at"))
    cities = [i for i, t in enumerate(types) if t == "city"]
    for k in range(new_people):
        idx = len(ids)
        ids.append(f"e{idx:05d}")
        names.append(f"Newcomer {seed}-{k}")
        types.append(PERSON)
        facts.append((idx, cities[int(gen.integers(len(cities)))], "born_in"))
        facts.append((idx, companies[int(gen.integers(len(companies)))], "works_at"))
    return KG.build(ids, names, types, facts)


@dataclass(frozen=True)
class Snapshot:
    version: int
    label: str
    path: list[str]
    summary: str
    neighbours: list[str]


def history(archive: Archive, entity: int) -> list[Snapshot]:
    """How ``entity``'s super-nodes, the summary of the smallest group holding it, and its facts evolve across
    every version in the archive."""
    out: list[Snapshot] = []
    for t in archive.trailers:
        meta = archive.meta(t.version)
        if entity >= int(meta["entities"]):
            continue
        chain = archive.locate(entity, t.version)
        records = archive.records(t.version)
        path = [f"S{lvl}.{cid}" for lvl, cid in enumerate(chain, start=1)]
        group = next(
            (records[(lvl, cid)] for lvl, cid in enumerate(chain, start=1) if (lvl, cid) in records),
            None,
        )
        leaf = records.get((0, entity))
        neighbours: list[str] = []
        if leaf is not None:
            line = str(leaf["line"])
            _, _, facts = line.partition(": ")
            neighbours = [part.strip().strip('"') for part in facts.split(";")[1:]]
        out.append(
            Snapshot(
                version=t.version,
                label=str(meta.get("label", "")),
                path=path,
                summary=str(group["line"]) if group is not None else "",
                neighbours=neighbours,
            )
        )
    return out


def find_entity(archive: Archive, entity: str) -> int | None:
    """An entity index from its index or exact name (looked up in the newest version's entity lines)."""
    if entity.isdigit():
        return int(entity)
    for (level, cid), rec in archive.records().items():
        if level == 0 and str(rec["line"]).startswith((f"- {entity}: ", f'- "{entity}": ')):
            return cid
    return None


def churn(path: Path, hierarchies: list[Hierarchy], labels: list[str]) -> list[dict[str, Any]]:
    """Append each hierarchy in turn; report blocks and bytes added per version."""
    if path.exists():
        path.unlink()
    rows = []
    for hier, label in zip(hierarchies, labels, strict=True):
        res = append(path, hier, label)
        rows.append(
            {
                "version": res.version,
                "label": label,
                "blocks": res.blocks,
                "new_blocks": res.new_blocks,
                "bytes_added": res.bytes_added,
                "size": res.size,
            }
        )
    return rows


def world_versions(world: World, steps: int = 2, seed: int = 11) -> list[KG]:
    """The demo's version sequence: the world, then ``steps`` rounds of moves and newcomers."""
    out = [world.kg]
    for s in range(steps):
        out.append(evolve(out[-1], new_people=5, moves=8, seed=seed + s))
    return out


CHURN_EDITS = ((0, 0), (2, 0), (8, 5), (40, 20))
CHURN_ENTITIES = 2000


def churn_study(out: Path, command: str, entities: int = CHURN_ENTITIES) -> dict[str, Any]:
    """Archive growth when a graph changes a little, for our hierarchy and the baselines.

    For every edit (people who change employer, people who join), each hierarchy is built for the old and the
    new graph and both are appended to one archive; the share of the first version's size that the second
    version adds is the churn. An unchanged graph adds only a meta block, a directory and a trailer.
    """
    import json
    import tempfile

    from scagp.baselines import leiden_available, leiden_hierarchy, random_similarity_hierarchy
    from scagp.datasets import make_world
    from scagp.eval import IDENTITY_WEIGHT
    from scagp.hierarchy import build_hierarchy

    old = make_world(entities, 1, 7).kg
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for moves, joins in CHURN_EDITS:
            new = evolve(old, new_people=joins, moves=moves, seed=3) if (moves or joins) else old
            pairs: dict[str, tuple[Hierarchy, Hierarchy]] = {}
            ours_old, ours_new = build_hierarchy(old), build_hierarchy(new)
            pairs["ours"] = (ours_old, ours_new)
            pairs["ours_identity"] = (
                build_hierarchy(old, identity_weight=IDENTITY_WEIGHT),
                build_hierarchy(new, identity_weight=IDENTITY_WEIGHT),
            )
            if leiden_available():
                pairs["leiden"] = (
                    leiden_hierarchy(old, [lv.k for lv in ours_old.levels[1:]]),
                    leiden_hierarchy(new, [lv.k for lv in ours_new.levels[1:]]),
                )
            pairs["random_similarity"] = (random_similarity_hierarchy(old), random_similarity_hierarchy(new))
            for name, (a, b) in pairs.items():
                res = churn(Path(tmp) / f"{name}.kgt", [a, b], ["before", "after"])
                rows.append(
                    {
                        "moves": moves,
                        "joins": joins,
                        "hierarchy": name,
                        "blocks": res[1]["blocks"],
                        "new_blocks": res[1]["new_blocks"],
                        "first_version_bytes": res[0]["size"],
                        "bytes_added": res[1]["bytes_added"],
                        "growth": round(res[1]["bytes_added"] / res[0]["size"], 3),
                    }
                )
    doc = {
        "protocol": "semantic-ca-graph-pruning",
        "task": "archive_growth_per_edit",
        "entities": entities,
        "rows": rows,
        "generated_by": command,
    }
    doc["diagnosis"] = _diagnose(old, evolve(old, new_people=0, moves=2, seed=3))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def _diagnose(old: KG, new: KG) -> dict[str, Any]:
    """Why two moves rewrite most of our archive: which levels move, and what the partial chains cost."""
    import tempfile

    import numpy as np

    from scagp.hierarchy import build_hierarchy

    a, b = build_hierarchy(old), build_hierarchy(new)
    stable = []
    for level in range(1, min(a.depth, b.depth)):
        la, lb = a.levels[level], b.levels[level]
        same = la.cluster_ids[la.assign[: old.n]] == lb.cluster_ids[lb.assign[: old.n]]
        stable.append(round(float(np.mean(same)), 3))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nochain.kgt"
        first = append_version(path, Cutter(a), "before", strip_chains=True)
        second = append_version(path, Cutter(b), "after", strip_chains=True)
    return {
        "edit": {"moves": 2, "joins": 0},
        "levels_before": [lv.k for lv in a.levels],
        "levels_after": [lv.k for lv in b.levels],
        "share_of_entities_keeping_their_cluster_by_level": stable,
        "growth_without_partial_chains": round(second.bytes_added / first.size, 3),
        "new_blocks_without_partial_chains": [second.new_blocks, second.blocks],
    }
