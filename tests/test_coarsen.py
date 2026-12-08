from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from scagp.coarsen import Neighbourhood, compact, run_automaton, sweep
from scagp.datasets import make_world, sanity_graphs
from scagp.graph import KG
from scagp.hierarchy import Hierarchy, build_hierarchy


def check_hierarchy(hier: Hierarchy, fanout: int = 8) -> None:
    kg = hier.kg
    prev_k = None
    for li, lv in enumerate(hier.levels):
        # assignment is a partition of the leaves onto 0..k-1, every super-node non-empty
        assert lv.assign.shape == (kg.n,)
        assert set(lv.assign.tolist()) == set(range(lv.k))
        assert int(lv.size.sum()) == kg.n
        assert np.array_equal(np.bincount(lv.assign, minlength=lv.k), lv.size)
        # cluster id is the smallest leaf inside, strictly increasing
        for node in range(lv.k):
            assert int(lv.cluster_ids[node]) == min(hier.members(li, node))
        assert np.all(np.diff(lv.cluster_ids) > 0)
        # edges + internal counts account for every fact exactly once
        assert sum(lv.edges.values()) + sum(sum(c.values()) for c in lv.internal) == len(kg.facts)
        assert all(a != b for a, b, _ in lv.edges)
        if li == 0:
            assert np.array_equal(lv.assign, np.arange(kg.n))
        else:
            assert prev_k is not None
            assert lv.k < prev_k, "each level strictly reduces the node count"
            flat = sorted(c for ch in lv.children for c in ch)
            assert flat == list(range(prev_k)), "children partition the level below"
            assert max(len(ch) for ch in lv.children) <= fanout
            below = hier.levels[li - 1]
            for leaf in range(kg.n):
                assert hier.parent(li - 1, int(below.assign[leaf])) == int(lv.assign[leaf])
        prev_k = lv.k


def test_sanity_graphs_build_valid_hierarchies() -> None:
    for kg in sanity_graphs().values():
        hier = build_hierarchy(kg)
        check_hierarchy(hier)
        assert hier.levels[-1].k < kg.n


def test_world_hierarchy_is_valid_and_reaches_a_few_nodes() -> None:
    hier = build_hierarchy(make_world(300, 5, seed=3).kg)
    check_hierarchy(hier)
    assert hier.levels[-1].k <= 4
    assert hier.depth >= 4


def test_coarsening_is_deterministic(tmp_path: Path) -> None:
    kg = make_world(240, 5, seed=11).kg
    a, b = build_hierarchy(kg), build_hierarchy(kg)
    assert a.depth == b.depth
    for la, lb in zip(a.levels, b.levels, strict=True):
        assert np.array_equal(la.assign, lb.assign)
        assert la.edges == lb.edges
    a.save(tmp_path / "h.pkl")
    c = Hierarchy.load(tmp_path / "h.pkl")
    assert all(np.array_equal(x.assign, y.assign) for x, y in zip(a.levels, c.levels, strict=True))


random_graphs = st.integers(min_value=2, max_value=30).flatmap(
    lambda n: st.tuples(
        st.just(n),
        st.lists(
            st.tuples(st.integers(0, n - 1), st.integers(0, n - 1), st.sampled_from(["r", "q"])), max_size=60
        ),
        st.lists(st.sampled_from(["a", "b", "c"]), min_size=n, max_size=n),
        st.booleans(),
    )
)


@settings(max_examples=60, deadline=None)
@given(random_graphs, st.integers(min_value=2, max_value=6))
def test_every_level_is_a_valid_nested_partition(case: tuple, fanout: int) -> None:  # type: ignore[type-arg]
    n, edges, types, directed = case
    ids = [f"n{i}" for i in range(n)]
    kg = KG.build(ids, ids, types, edges, directed=directed)
    hier = build_hierarchy(kg, fanout=fanout, dim=64)
    check_hierarchy(hier, fanout=fanout)


def test_mutually_similar_pair_does_not_oscillate() -> None:
    # plain synchronous label propagation swaps these two labels forever
    nb = Neighbourhood(np.array([0, 1]), np.array([1, 0]), np.array([0.9, 0.9]))
    labels, sweeps = run_automaton(2, nb)
    assert labels.tolist() == [0, 0]
    assert sweeps < 10


def test_sweep_respects_fanout_and_prefers_strong_votes() -> None:
    # nodes 1..4 all want to join node 0; room for 2 more members with fanout 3
    v = np.array([1, 2, 3, 4, 0, 0, 0, 0])
    u = np.array([0, 0, 0, 0, 1, 2, 3, 4])
    w = np.array([0.5, 0.9, 0.7, 0.9, 0.5, 0.9, 0.7, 0.9])
    new = sweep(np.arange(5), Neighbourhood(v, u, w), fanout=3)
    assert new.tolist() == [0, 1, 0, 3, 0]


def test_compact_orders_by_first_member() -> None:
    assert compact(np.array([4, 4, 0, 4, 9])).tolist() == [0, 0, 1, 0, 2]
