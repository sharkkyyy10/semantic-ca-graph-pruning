"""Budgeted views of a hierarchy: a uniform level, or a query-focused mixed-resolution cut.

**Uniform.** The finest level whose whole YAML serialisation fits the budget. When even the top level does
not fit, its largest super-nodes are kept first.

**Mixed (query-focused).** A progressive zoom that a client can run with nothing but the hierarchy's tiles:

1. The *frontier* starts as the top level: a partition of the graph into a few super-nodes.
2. Every super-node on the path from the top to each query entity is expanded (replaced by its children).
3. Personalised PageRank runs on the *frontier graph*: frontier elements are nodes, two elements are linked
   with weight equal to the number of facts between their members. The restart vector sits on the elements
   holding the query entities. The super-node with the most PPR mass is expanded next; repeat. Expansions
   never depend on the budget, so one descent serves every budget: a budget of ``B`` tokens allows
   ``B // TOKENS_PER_EXPANSION`` expansions after the query paths.
4. Lines are chosen greedily by PPR mass per character (the query entities first) until the budget is full.

Expanding one super-node changes only the frontier graph, so the PPR mass is exactly what a client sees after
fetching the tiles of the elements it expanded.

The token count of a context is ``ceil(chars / 4)``, so lines are packed against ``4 * budget`` characters.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from scagp.hierarchy import Hierarchy
from scagp.rand import rng
from scagp.summary import Summariser
from scagp.tokens import tokens

Element = tuple[int, int]
TOKENS_PER_EXPANSION = 4
PPR_RESTART = 0.25
PPR_ITERATIONS = 30


@dataclass(frozen=True)
class Context:
    """A rendered context: its YAML text, the elements shown and the tiles fetched to build it."""

    text: str
    tokens: int
    budget: int
    shown: tuple[Element, ...]
    leaves: frozenset[int]
    fetched: tuple[Element, ...] = ()
    frontier_size: int = 0
    expanded: tuple[Element, ...] = ()

    def supports(self, subject_leaf: int) -> bool:
        """A fact is supported when its subject's entity line (which lists all its facts) is shown."""
        return subject_leaf in self.leaves


@dataclass
class _State:
    frontier: list[Element]
    owner: np.ndarray
    fetched: list[Element] = field(default_factory=list)
    expanded: list[Element] = field(default_factory=list)


class Cutter:
    """Uniform and mixed-resolution cuts of one hierarchy."""

    def __init__(self, hier: Hierarchy, summariser: Summariser | None = None) -> None:
        self.hier = hier
        self.summ = summariser or Summariser(hier)
        kg = hier.kg
        self.s_arr = np.fromiter((f.s for f in kg.facts), dtype=np.int64, count=len(kg.facts))
        self.o_arr = np.fromiter((f.o for f in kg.facts), dtype=np.int64, count=len(kg.facts))
        self.top = hier.depth - 1

    # -------------------------------------------------------------------------------- elements

    def canonical(self, level: int, node: int) -> Element:
        """The lowest level with the same members (skips chains of single-child super-nodes)."""
        lv = self.hier.levels
        while level > 0 and len(lv[level].children[node]) == 1:
            node = lv[level].children[node][0]
            level -= 1
        if level > 0 and int(lv[level].size[node]) == 1:
            return (0, int(lv[level].cluster_ids[node]))
        return (level, node)

    def children(self, e: Element) -> list[Element]:
        level, node = e
        if level == 0:
            return []
        return [self.canonical(level - 1, c) for c in self.hier.levels[level].children[node]]

    def is_leaf(self, e: Element) -> bool:
        return e[0] == 0

    def members(self, e: Element) -> list[int]:
        return self.hier.members(e[0], e[1])

    def line(self, e: Element) -> str:
        return self.summ.line(e[0], e[1])

    def chars(self, e: Element) -> int:
        return len(self.line(e)) + 1

    def top_elements(self) -> list[Element]:
        return [self.canonical(self.top, i) for i in range(self.hier.levels[self.top].k)]

    # -------------------------------------------------------------------------------- uniform

    def uniform(self, budget: int) -> Context:
        limit = 4 * budget
        for level in range(self.hier.depth):
            elems = [(level, i) for i in range(self.hier.levels[level].k)]
            if sum(self.chars(e) for e in elems) <= limit:
                return self._render(
                    elems, budget, fetched=elems, frontier_size=len(elems), expanded=self._above(level)
                )
        level = self.top
        elems = sorted(
            ((level, i) for i in range(self.hier.levels[level].k)),
            key=lambda e: (-int(self.hier.levels[level].size[e[1]]), e[1]),
        )
        return self._pack(elems, budget, fetched=elems, frontier_size=len(elems), expanded=())

    def _above(self, level: int) -> list[Element]:
        """Canonical super-nodes strictly above ``level``: what a client opens to list every node of it."""
        out: set[Element] = set()
        for lv in range(level + 1, self.hier.depth):
            for node in range(self.hier.levels[lv].k):
                e = self.canonical(lv, node)
                if e[0] > level:
                    out.add(e)
        return sorted(out)

    # -------------------------------------------------------------------------------- mixed

    def _start(self) -> _State:
        frontier = self.top_elements()
        owner = np.empty(self.hier.kg.n, dtype=np.int64)
        for idx, e in enumerate(frontier):
            owner[self.members(e)] = idx
        return _State(frontier=frontier, owner=owner, fetched=list(frontier))

    def _expand(self, st: _State, idx: int) -> None:
        e = st.frontier[idx]
        st.expanded.append(e)
        kids = self.children(e)
        st.frontier[idx] = kids[0]
        st.owner[self.members(kids[0])] = idx
        for kid in kids[1:]:
            st.owner[self.members(kid)] = len(st.frontier)
            st.frontier.append(kid)
        st.fetched.extend(kids)

    def frontier_graph(self, st: _State) -> sp.csr_matrix:
        m = len(st.frontier)
        a, b = st.owner[self.s_arr], st.owner[self.o_arr]
        keep = a != b
        a, b = a[keep], b[keep]
        w = sp.csr_matrix(
            (np.ones(2 * a.size), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(m, m)
        )
        w.sum_duplicates()
        return w

    def ppr(self, st: _State, query: Sequence[int]) -> np.ndarray:
        m = len(st.frontier)
        seed = np.zeros(m)
        if query:
            for q in query:
                seed[st.owner[q]] += 1.0
        else:
            for i, e in enumerate(st.frontier):
                seed[i] = len(self.members(e))
        seed /= seed.sum()
        w = self.frontier_graph(st)
        deg = np.asarray(w.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        walk = sp.diags(inv) @ w
        p = seed.copy()
        dangling = deg == 0
        for _ in range(PPR_ITERATIONS):
            spread = walk.T @ p + p[dangling].sum() * seed
            p = PPR_RESTART * seed + (1 - PPR_RESTART) * spread
        return np.asarray(p)

    def mixed(
        self, query: Sequence[int], budgets: Iterable[int], *, mode: str = "ppr", seed: int = 0
    ) -> dict[int, Context]:
        """One progressive descent; a context per budget. ``mode="random"`` is the random-cut control."""
        budgets = sorted(set(budgets))
        st = self._start()
        rand = rng(seed)
        prio: dict[Element, float] = {}
        if mode == "ppr":
            for q in query:
                while True:
                    idx = int(st.owner[q])
                    if self.is_leaf(st.frontier[idx]):
                        break
                    self._expand(st, idx)
        elif mode != "random":
            raise ValueError(f"unknown mode {mode}")
        steps_for = {b: b // TOKENS_PER_EXPANSION for b in budgets}
        out: dict[int, Context] = {}
        step = 0
        pending = list(budgets)
        while pending:
            if mode == "ppr":
                mass = self.ppr(st, query)
            else:
                for e in st.frontier:
                    if e not in prio:
                        prio[e] = float(rand.random())
                mass = np.array([prio[e] for e in st.frontier])
            expandable = [i for i, e in enumerate(st.frontier) if not self.is_leaf(e)]
            while pending and (steps_for[pending[0]] <= step or not expandable):
                b = pending.pop(0)
                first = [st.frontier[int(st.owner[q])] for q in query] if mode == "ppr" else []
                out[b] = self._select(st, mass, b, first)
            if not pending or not expandable:
                continue
            if mode == "ppr":
                best = min(expandable, key=lambda i: (-round(float(mass[i]), 12), st.frontier[i]))
            else:
                best = expandable[int(rand.integers(len(expandable)))]
            self._expand(st, best)
            step += 1
        return out

    def flat(self, query: Sequence[int], budgets: Iterable[int]) -> dict[int, Context]:
        """No hierarchy: PPR on the whole entity graph, then entity lines by mass per character."""
        n = self.hier.kg.n
        st = _State(frontier=[(0, i) for i in range(n)], owner=np.arange(n, dtype=np.int64))
        mass = self.ppr(st, query)
        first = [(0, q) for q in query]
        st.fetched = list(st.frontier)
        return {b: self._select(st, mass, b, first) for b in sorted(set(budgets))}

    def _select(self, st: _State, mass: np.ndarray, budget: int, first: list[Element]) -> Context:
        order = sorted(
            range(len(st.frontier)),
            key=lambda i: (-round(float(mass[i]) / self.chars(st.frontier[i]), 14), st.frontier[i]),
        )
        firsts = list(dict.fromkeys(first))
        rest = [st.frontier[i] for i in order if st.frontier[i] not in set(firsts)]
        return self._pack(
            firsts + rest,
            budget,
            fetched=list(st.fetched),
            frontier_size=len(st.frontier),
            expanded=list(st.expanded),
        )

    # -------------------------------------------------------------------------------- render

    def _pack(
        self,
        ordered: Sequence[Element],
        budget: int,
        fetched: Sequence[Element],
        frontier_size: int,
        expanded: Sequence[Element] = (),
    ) -> Context:
        """Greedy packing in priority order: take every line that still fits."""
        limit = 4 * budget
        used = 0
        chosen: list[Element] = []
        for e in ordered:
            c = self.chars(e)
            if used + c <= limit:
                chosen.append(e)
                used += c
        return self._render(chosen, budget, fetched, frontier_size, expanded)

    def _render(
        self,
        elems: Sequence[Element],
        budget: int,
        fetched: Sequence[Element],
        frontier_size: int,
        expanded: Sequence[Element] = (),
    ) -> Context:
        text = "".join(self.line(e) + "\n" for e in elems)
        leaves = frozenset(int(self.hier.levels[0].cluster_ids[e[1]]) for e in elems if self.is_leaf(e))
        # singleton super-nodes are canonicalised to leaves, but uniform levels may still hold them
        extra = {
            int(self.hier.levels[e[0]].cluster_ids[e[1]])
            for e in elems
            if e[0] > 0 and int(self.hier.levels[e[0]].size[e[1]]) == 1
        }
        n_tokens = tokens(text)
        if n_tokens > budget:
            raise AssertionError(f"context of {n_tokens} tokens exceeds the budget of {budget}")
        return Context(
            text=text,
            tokens=n_tokens,
            budget=budget,
            shown=tuple(elems),
            leaves=frozenset(leaves | extra),
            fetched=tuple(fetched),
            frontier_size=frontier_size,
            expanded=tuple(expanded),
        )


def support_recall(ctx: Context, subjects: Sequence[int]) -> float:
    """Share of gold facts (given by their subject leaves) whose entity line is in the context."""
    if not subjects:
        return math.nan
    return sum(1 for s in subjects if ctx.supports(s)) / len(subjects)


def find_entities(hier: Hierarchy, text: str) -> list[int]:
    """Entities named in ``text`` (longest names first, non-overlapping), in order of appearance."""
    kg = hier.kg
    lowered = text.lower()
    taken = [False] * len(lowered)
    hits: list[tuple[int, int]] = []
    for i in sorted(range(kg.n), key=lambda i: (-len(kg.names[i]), i)):
        name = kg.names[i].lower()
        if not name:
            continue
        start = lowered.find(name)
        while start >= 0:
            end = start + len(name)
            before_ok = start == 0 or not lowered[start - 1].isalnum()
            after_ok = end == len(lowered) or not lowered[end].isalnum()
            if before_ok and after_ok and not any(taken[start:end]):
                for j in range(start, end):
                    taken[j] = True
                hits.append((start, i))
                break
            start = lowered.find(name, start + 1)
    return [i for _, i in sorted(hits)]
