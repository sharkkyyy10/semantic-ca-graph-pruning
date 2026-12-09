import json
import time
from pathlib import Path

import numpy as np
import pytest

from scagp import bench
from scagp.baselines import leiden_available, leiden_hierarchy, pair_uniform, random_similarity_hierarchy
from scagp.datasets import World, make_world, sanity_graphs
from scagp.eval import FLAT_PPR, LEIDEN, OURS_MIXED, OURS_UNIFORM, RANDOM_CUT, evaluate
from scagp.hierarchy import build_hierarchy
from tests.test_coarsen import check_hierarchy


def test_world_is_seeded_and_questions_are_grounded(tmp_path: Path) -> None:
    a, b = make_world(200, 30, seed=9), make_world(200, 30, seed=9)
    assert a.kg == b.kg
    assert a.questions == b.questions
    assert make_world(200, 30, seed=10).kg != a.kg
    facts = {(a.kg.ids[f.s], f.rel, a.kg.ids[f.o]) for f in a.kg.facts}
    for q in a.questions:
        assert 1 <= q.hops <= 3
        assert q.support and all(f in facts for f in q.support)
        assert all(e in a.kg.ids for e in q.query)
        # the question names its query entities
        assert all(a.kg.names[a.kg.index(e)] in q.text for e in q.query)
    a.save(tmp_path / "w")
    assert World.load(tmp_path / "w") == a


def test_sanity_graphs_are_loaded() -> None:
    g = sanity_graphs()
    assert {k: v.n for k, v in g.items()} == {"karate": 34, "les_miserables": 77, "florentine_families": 15}


def test_random_similarity_is_symmetric_seeded_and_uniformish() -> None:
    sim = pair_uniform(3)
    v = np.arange(2000)
    u = (v * 7 + 3) % 2000
    assert np.array_equal(sim(v, u, 1), sim(u, v, 1))
    assert not np.array_equal(sim(v, u, 1), sim(v, u, 2))
    assert not np.array_equal(sim(v, u, 1), pair_uniform(4)(v, u, 1))
    x = sim(v, u, 1)
    assert x.min() >= 0.0 and x.max() < 1.0
    assert abs(float(x.mean()) - 0.5) < 0.05
    check_hierarchy(random_similarity_hierarchy(make_world(150, 1, seed=2).kg))


@pytest.mark.skipif(not leiden_available(), reason="leidenalg wheels are unavailable on this platform")
def test_leiden_baseline_smoke() -> None:
    kg = make_world(200, 1, seed=4).kg
    ours = build_hierarchy(kg)
    targets = [lv.k for lv in ours.levels[1:]]
    leiden = leiden_hierarchy(kg, targets)
    check_hierarchy(leiden, fanout=kg.n)
    assert leiden.depth >= 3
    assert leiden.levels[-1].k <= 4
    # deterministic for a fixed seed
    again = leiden_hierarchy(kg, targets)
    assert [lv.k for lv in again.levels] == [lv.k for lv in leiden.levels]


def test_evaluate_reports_every_method_and_sane_orderings() -> None:
    ev = evaluate(make_world(200, 25, seed=6), [64, 512])
    assert {OURS_MIXED, OURS_UNIFORM, RANDOM_CUT, FLAT_PPR} <= set(ev.results)
    if leiden_available():
        assert LEIDEN in ev.results
    mean = {m: {b: float(np.mean(r.recall[b])) for b in ev.budgets} for m, r in ev.results.items()}
    assert mean[OURS_MIXED][512] > mean[RANDOM_CUT][512]
    assert mean[OURS_MIXED][512] > mean[OURS_UNIFORM][512]
    assert mean[OURS_MIXED][512] >= mean[OURS_MIXED][64]
    assert all(len(r.recall[64]) == 25 for r in ev.results.values())


def test_quick_bench_is_fast_and_well_formed(tmp_path: Path) -> None:
    out = tmp_path / "mbb.json"
    t = time.perf_counter()
    bench.run(quick=True, out=out, command="scagp bench --quick")
    assert time.perf_counter() - t < 120, "bench --quick must finish in under 2 minutes"
    doc = json.loads(out.read_text())
    assert doc["protocol"] == "semantic-ca-graph-pruning"
    assert doc["quality_metric"] == "answer_support_recall"
    methods = [r["method"] for r in doc["runs"]]
    assert methods[0] == OURS_MIXED
    assert any(m.startswith("baseline:") for m in methods)
    for run in doc["runs"]:
        budgets = [p["budget"] for p in run["points"]]
        assert budgets == sorted(budgets) == list(bench.BUDGETS)
        for p in run["points"]:
            assert p["ci_low"] <= p["quality"] <= p["ci_high"]


def test_large_worlds_get_unique_names_without_stalling() -> None:
    t = time.perf_counter()
    kg = make_world(4000, 1, seed=7).kg
    assert time.perf_counter() - t < 30
    assert len(set(kg.names)) == kg.n


def test_scaling_reports_bytes_against_the_whole_graph(tmp_path: Path) -> None:
    doc = bench.scaling(tmp_path / "s.json", command="test", sizes=(300,))
    row = doc["rows"][0]
    assert row["entities"] == 300
    assert set(row["mean_bytes"]) == {"64", "256", "1024"}
    assert row["mean_bytes"]["64"] <= row["mean_bytes"]["256"] <= row["mean_bytes"]["1024"] <= row["archive"]
    assert json.loads((tmp_path / "s.json").read_text())["generated_by"] == "test"
