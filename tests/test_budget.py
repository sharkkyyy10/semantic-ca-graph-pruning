from functools import lru_cache

import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from scagp.budget import Cutter, find_entities, support_recall
from scagp.datasets import World, make_world, sanity_graphs
from scagp.hierarchy import Hierarchy, build_hierarchy
from scagp.summary import Summariser, plural, yaml_item
from scagp.tokens import tokens

BUDGETS = [16, 64, 128, 256, 400, 512, 1024, 2048]


@lru_cache(maxsize=1)
def world() -> tuple[World, Hierarchy, Cutter]:
    w = make_world(300, 40, seed=5)
    h = build_hierarchy(w.kg)
    return w, h, Cutter(h)


def test_uniform_never_exceeds_budget_and_picks_finest_fitting_level() -> None:
    _, h, cut = world()
    for b in BUDGETS:
        ctx = cut.uniform(b)
        assert ctx.tokens <= b
        assert tokens(ctx.text) == ctx.tokens
    whole = sum(len(cut.line((0, i))) + 1 for i in range(h.kg.n))
    big = cut.uniform(whole // 4 + 1)
    assert {e[0] for e in big.shown} == {0}
    assert len(big.shown) == h.kg.n


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=0, max_value=39), st.integers(min_value=1, max_value=3000))
def test_mixed_never_exceeds_budget(qi: int, budget: int) -> None:
    w, h, cut = world()
    q = w.questions[qi]
    query = [h.kg.index(e) for e in q.query]
    for mode in ("ppr", "random"):
        ctx = cut.mixed(query, [budget], mode=mode, seed=qi)[budget]
        assert ctx.tokens <= budget
        assert tokens(ctx.text) == ctx.tokens


def test_mixed_cut_contains_the_query_entities() -> None:
    w, h, cut = world()
    for q in w.questions:
        query = [h.kg.index(e) for e in q.query]
        ctxs = cut.mixed(query, BUDGETS)
        for b, ctx in ctxs.items():
            # the query entities' own lines come first, whenever they fit
            need = sum(len(cut.line((0, x))) + 1 for x in dict.fromkeys(query))
            if need <= 4 * b:
                assert all(x in ctx.leaves for x in query), (q.qid, b)
                assert all(ctx.shown[i] == (0, x) for i, x in enumerate(dict.fromkeys(query)))


def test_more_budget_never_hurts_mixed_recall_on_average() -> None:
    w, h, cut = world()
    means = []
    for b in [64, 256, 1024]:
        vals = []
        for q in w.questions:
            ctx = cut.mixed([h.kg.index(e) for e in q.query], [b])[b]
            vals.append(support_recall(ctx, [h.kg.index(s) for s, _, _ in q.support]))
        means.append(sum(vals) / len(vals))
    assert means == sorted(means)
    assert means[-1] > 0.9


def test_contexts_are_valid_yaml_and_list_the_shown_lines() -> None:
    w, h, cut = world()
    q = w.questions[0]
    ctx = cut.mixed([h.kg.index(e) for e in q.query], [512])[512]
    items = yaml.safe_load(ctx.text)
    assert isinstance(items, list)
    assert len(items) == len(ctx.shown)
    assert all(isinstance(x, dict) and len(x) == 1 for x in items)
    uni = yaml.safe_load(cut.uniform(512).text)
    assert isinstance(uni, list)


def test_entity_lines_list_every_outgoing_fact() -> None:
    _, h, cut = world()
    kg = h.kg
    for leaf in range(0, kg.n, 17):
        line = cut.line((0, leaf))
        for f in kg.facts:
            if f.s == leaf:
                assert f.rel in line and kg.names[f.o] in line


def test_summaries_follow_the_template_and_link_children() -> None:
    _, h, _ = world()
    summ = Summariser(h)
    top = h.depth - 1
    for node in range(h.levels[top].k):
        s = summ.summary(top, node)
        assert s.sid.startswith(f"S{top}.") or s.size == 1
        assert "key: " in s.text
        assert len(s.key) <= 3
        child_ids = {int(h.levels[top - 1].cluster_ids[c]) for c in h.levels[top].children[node]}
        assert set(s.children) == child_ids
        assert s.size == len(h.members(top, node))


def test_mostly_phrase_counts_members() -> None:
    kg = sanity_graphs()["florentine_families"]
    h = build_hierarchy(kg)
    summ = Summariser(h)
    lv = h.depth - 1
    text = summ.summary(lv, 0).text
    assert text.startswith(f"{kg.n} nodes")


def test_yaml_quoting_round_trips() -> None:
    for key, value in [("a: b", "c"), ("yes", "1.5"), ("#x", "- y"), ("plain", "text; more, items")]:
        parsed = yaml.safe_load(yaml_item(key, value))
        assert parsed == [{key: value}]
    assert plural("company", 2) == "companies"
    assert plural("node", 1) == "node"


def test_find_entities_prefers_longest_names() -> None:
    _, h, _ = world()
    kg = h.kg
    a, b = kg.names[10], kg.names[200]
    found = find_entities(h, f"What links {a} and {b}?")
    assert found == [10, 200]
    assert find_entities(h, "nothing here") == []
