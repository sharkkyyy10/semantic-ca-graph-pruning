from collections import Counter

import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scagp.graph import KG
from scagp.wl import distance_shells, signatures, stable_hash, wl_colours


def kg_from_edges(n: int, edges: list[tuple[int, int]], types: list[str] | None = None) -> KG:
    ids = [f"n{i}" for i in range(n)]
    return KG.build(ids, ids, types or ["node"] * n, [(u, v, "edge") for u, v in edges], directed=False)


def permuted(kg: KG, perm: list[int]) -> KG:
    """Relabel node i as perm[i] (and rename ids so the new graph is a genuine relabelling)."""
    inv = {p: i for i, p in enumerate(perm)}
    ids = [f"m{j}" for j in range(kg.n)]
    types = [kg.types[inv[j]] for j in range(kg.n)]
    facts = [(perm[f.s], perm[f.o], f.rel) for f in kg.facts]
    return KG.build(ids, ids, types, facts, directed=kg.directed)


def row_multiset(sig: np.ndarray) -> list[tuple[float, ...]]:
    return sorted(tuple(np.round(r, 9)) for r in sig)


def colour_histograms(kg: KG, h: int) -> list[Counter[int]]:
    return [Counter(c) for c in wl_colours(kg, h)]


def test_stable_hash_is_deterministic() -> None:
    assert stable_hash("a", 1) == stable_hash("a", 1)
    assert stable_hash("a", 1) != stable_hash("a", 2)
    assert stable_hash("x") == 6033959707595660665


graphs = st.integers(min_value=2, max_value=9).flatmap(
    lambda n: st.tuples(
        st.just(n),
        st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=18),
        st.lists(st.sampled_from(["a", "b"]), min_size=n, max_size=n),
        st.permutations(list(range(n))),
    )
)


@settings(max_examples=60, deadline=None)
@given(graphs)
def test_isomorphic_graphs_have_equal_signature_multisets(
    case: tuple[int, list[tuple[int, int]], list[str], list[int]],
) -> None:
    n, edges, types, perm = case
    g = kg_from_edges(n, edges, types)
    g2 = permuted(g, perm)
    assert row_multiset(signatures(g, dim=64)) == row_multiset(signatures(g2, dim=64))
    assert colour_histograms(g, 2) == colour_histograms(g2, 2)
    # signatures follow the nodes they belong to
    s1, s2 = signatures(g, dim=64), signatures(g2, dim=64)
    for i in range(n):
        assert np.allclose(s1[i], s2[perm[i]])


@settings(max_examples=80, deadline=None)
@given(graphs, graphs)
def test_whenever_networkx_1wl_distinguishes_so_do_our_colours(a: tuple, b: tuple) -> None:  # type: ignore[type-arg]
    ga = kg_from_edges(a[0], a[1], a[2])
    gb = kg_from_edges(b[0], b[1], b[2])

    def nxg(kg: KG) -> nx.Graph:  # type: ignore[type-arg]
        g: nx.Graph = nx.Graph()  # type: ignore[type-arg]
        g.add_nodes_from((i, {"t": kg.types[i]}) for i in range(kg.n))
        g.add_edges_from((f.s, f.o) for f in kg.facts)
        return g

    hash_a = nx.weisfeiler_lehman_graph_hash(nxg(ga), node_attr="t", iterations=2)
    hash_b = nx.weisfeiler_lehman_graph_hash(nxg(gb), node_attr="t", iterations=2)
    if hash_a != hash_b:
        assert colour_histograms(ga, 2) != colour_histograms(gb, 2)


def test_known_non_isomorphic_pairs_are_distinguished() -> None:
    path = kg_from_edges(4, [(0, 1), (1, 2), (2, 3)])
    star = kg_from_edges(4, [(0, 1), (0, 2), (0, 3)])
    assert row_multiset(signatures(path)) != row_multiset(signatures(star))
    # Same degree sequence (3, 2, 2, 2, 1, 1, 1) but different trees: legs of length (2, 2, 2) against
    # legs of length (1, 2, 3). 1-WL separates them at iteration 1 (the centre sees different degrees).
    spider = kg_from_edges(7, [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)])
    caterpillar = kg_from_edges(7, [(0, 1), (0, 2), (2, 3), (0, 4), (4, 5), (5, 6)])
    assert sorted(spider.degrees()) == sorted(caterpillar.degrees())
    assert colour_histograms(spider, 2) != colour_histograms(caterpillar, 2)
    assert row_multiset(signatures(spider)) != row_multiset(signatures(caterpillar))


def test_relation_labels_and_directions_matter() -> None:
    ids = ["a", "b", "c"]
    g1 = KG.build(ids, ids, ["x", "x", "x"], [(0, 1, "r"), (1, 2, "r")])
    g2 = KG.build(ids, ids, ["x", "x", "x"], [(0, 1, "r"), (1, 2, "q")])
    g3 = KG.build(ids, ids, ["x", "x", "x"], [(0, 1, "r"), (2, 1, "r")])
    h1, h2, h3 = (colour_histograms(g, 1) for g in (g1, g2, g3))
    assert h1 != h2
    assert h1 != h3


def test_shells_partition_the_ball() -> None:
    g = kg_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    shells = distance_shells(g, 2)
    dense = [s.toarray() for s in shells]
    assert dense[0][0].tolist() == [1, 0, 0, 0, 0, 0]
    assert dense[1][0].tolist() == [0, 1, 0, 0, 0, 0]
    assert dense[2][0].tolist() == [0, 0, 1, 0, 0, 0]
    assert dense[1][2].tolist() == [0, 1, 0, 1, 0, 0]
    total = sum(dense)
    assert total.max() == 1


def test_signatures_are_unit_rows_and_similar_roles_are_close() -> None:
    sig = signatures(KG.from_networkx(nx.karate_club_graph()))
    assert np.allclose(np.linalg.norm(sig, axis=1), 1.0)
    # two leaves hanging off the same hub look alike; a leaf and the hub look less alike
    star = kg_from_edges(5, [(0, 1), (0, 2), (0, 3), (0, 4)])
    s = signatures(star)
    assert s[1] @ s[2] > 0.999
    assert s[1] @ s[0] < s[1] @ s[2]


def test_identity_weight_blends_in_shared_neighbours() -> None:
    # two leaves of one hub and one leaf of another hub: structurally all three are alike
    g = kg_from_edges(6, [(0, 1), (0, 2), (3, 4), (3, 5)])
    pure = signatures(g, dim=64)
    assert np.allclose(pure, signatures(g, dim=64, identity_weight=0.0))
    assert pure[1] @ pure[2] == pytest.approx(pure[1] @ pure[4])
    mixed = signatures(g, dim=64, identity_weight=0.8)
    assert np.allclose(np.linalg.norm(mixed, axis=1), 1.0)
    assert mixed[1] @ mixed[2] > mixed[1] @ mixed[4] + 0.1
    with pytest.raises(ValueError):
        signatures(g, identity_weight=1.5)
