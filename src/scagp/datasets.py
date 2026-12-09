"""Datasets: the networkx sanity graphs and a seeded synthetic knowledge world with exact question support.

The world follows the same design as the programme's GraphDiet world: people, companies, cities and products
linked by typed relations, with regional structure (people mostly work for companies in their own region, and
companies mostly supply companies nearby). Questions are relation paths of one to three hops that start at a
named entity; their gold support is exactly the facts on the path. A fifth of the questions compare two
entities and need both paths.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from scagp.graph import KG
from scagp.rand import rng

PERSON, COMPANY, CITY, PRODUCT = "person", "company", "city", "product"

_ONSETS = [
    "b",
    "br",
    "c",
    "d",
    "f",
    "g",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "z",
    "sh",
    "th",
    "j",
    "h",
]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "io", "ou"]
MAX_NAME_FAILURES = 10_000
_CODAS = ["", "n", "r", "s", "l", "m", "x", "nd", "rt", "th"]


def sanity_graphs() -> dict[str, KG]:
    """The networkx built-ins used as sanity checks (undirected, one relation, one type)."""
    return {
        "karate": KG.from_networkx(nx.karate_club_graph()),
        "les_miserables": KG.from_networkx(nx.les_miserables_graph()),
        "florentine_families": KG.from_networkx(nx.florentine_families_graph()),
    }


@dataclass(frozen=True)
class Question:
    """A question with the entities it names (``query``) and the facts that answer it (``support``)."""

    qid: str
    text: str
    query: tuple[str, ...]
    support: tuple[tuple[str, str, str], ...]
    hops: int


@dataclass(frozen=True)
class World:
    kg: KG
    questions: tuple[Question, ...]
    seed: int

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.kg.save(folder / "graph.json")
        doc = {"seed": self.seed, "questions": [asdict(q) for q in self.questions]}
        (folder / "questions.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")

    @staticmethod
    def load(folder: Path) -> World:
        kg = KG.load(folder / "graph.json")
        doc = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
        qs = tuple(
            Question(
                qid=q["qid"],
                text=q["text"],
                query=tuple(q["query"]),
                support=tuple((s, r, o) for s, r, o in q["support"]),
                hops=int(q["hops"]),
            )
            for q in doc["questions"]
        )
        return World(kg=kg, questions=qs, seed=int(doc["seed"]))


class _Names:
    def __init__(self, gen: np.random.Generator) -> None:
        self.gen = gen
        self.used: set[str] = set()
        self.extra: dict[int, int] = {}

    def word(self, syllables: int) -> str:
        """A new unique word. When the space of ``syllables``-syllable words is nearly used up (large worlds),
        it moves to longer words instead of drawing forever; small worlds never reach that point, so their
        names, and every draw after them, are unchanged."""
        asked = syllables
        syllables += self.extra.get(asked, 0)
        failures = 0
        while True:
            if failures >= MAX_NAME_FAILURES:
                syllables += 1
                self.extra[asked] = syllables - asked
                failures = 0
            parts = [
                str(self.gen.choice(_ONSETS)) + str(self.gen.choice(_VOWELS)) + str(self.gen.choice(_CODAS))
                for _ in range(syllables)
            ]
            w = "".join(parts).capitalize()
            if w not in self.used and 3 <= len(w) <= 12 + 4 * max(0, syllables - 2):
                self.used.add(w)
                return w
            failures += 1


_COMPANY_SUFFIX = [
    "Labs",
    "Works",
    "Systems",
    "Foods",
    "Motors",
    "Bank",
    "Energy",
    "Media",
    "Health",
    "Logistics",
]
_PRODUCT_KIND = ["X", "One", "Pro", "Lite", "Max", "Go", "Air", "Core"]


def make_world(n_entities: int = 600, n_questions: int = 200, seed: int = 7) -> World:
    """A seeded world of about ``n_entities`` entities and ``n_questions`` questions."""
    if n_entities < 40:
        raise ValueError("a world needs at least 40 entities")
    gen = rng(seed)
    names = _Names(gen)
    n_city = max(4, n_entities // 15)
    n_company = max(6, n_entities // 6)
    n_product = max(6, n_entities // 6)
    n_person = n_entities - n_city - n_company - n_product
    n_region = max(2, n_city // 4)

    ids: list[str] = []
    labels: list[str] = []
    types: list[str] = []

    def add(kind: str, name: str) -> int:
        ids.append(f"e{len(ids):05d}")
        labels.append(name)
        types.append(kind)
        return len(ids) - 1

    cities = [add(CITY, names.word(2)) for _ in range(n_city)]
    city_region = {c: i % n_region for i, c in enumerate(cities)}
    companies = [
        add(COMPANY, f"{names.word(2)} {_COMPANY_SUFFIX[int(gen.integers(len(_COMPANY_SUFFIX)))]}")
        for _ in range(n_company)
    ]
    products = [
        add(PRODUCT, f"{names.word(1)} {_PRODUCT_KIND[int(gen.integers(len(_PRODUCT_KIND)))]}")
        for _ in range(n_product)
    ]
    people = [add(PERSON, f"{names.word(1)} {names.word(2)}") for _ in range(n_person)]

    facts: list[tuple[int, int, str]] = []
    company_city: dict[int, int] = {}
    by_region: dict[int, list[int]] = {r: [] for r in range(n_region)}
    for co in companies:
        c = cities[int(gen.integers(n_city))]
        company_city[co] = c
        by_region[city_region[c]].append(co)
        facts.append((co, c, "located_in"))
    for r in range(n_region):
        if not by_region[r]:
            by_region[r].append(companies[r % n_company])

    def pick_company(region: int) -> int:
        pool = by_region[region] if gen.random() < 0.85 else companies
        return int(pool[int(gen.integers(len(pool)))])

    staff: dict[int, list[int]] = {co: [] for co in companies}
    for p in people:
        home = cities[int(gen.integers(n_city))]
        facts.append((p, home, "born_in"))
        co = pick_company(city_region[home])
        facts.append((p, co, "works_at"))
        staff[co].append(p)
    for co in companies:
        team = staff[co]
        if team:
            ceo = team[int(gen.integers(len(team)))]
            facts.append((ceo, co, "ceo_of"))
            founder = team[int(gen.integers(len(team)))]
            facts.append((founder, co, "founded"))
        for i in range(1, len(team)):
            if gen.random() < 0.35:
                facts.append((team[int(gen.integers(i))], team[i], "mentored"))
        region = city_region[company_city[co]]
        for _ in range(int(gen.integers(0, 3))):
            other = pick_company(region)
            if other != co:
                facts.append((co, other, "supplies"))
        if gen.random() < 0.08:
            other = pick_company(region)
            if other != co:
                facts.append((co, other, "acquired"))
    for i, prod in enumerate(products):
        maker = companies[i % n_company] if i < n_company else companies[int(gen.integers(n_company))]
        facts.append((maker, prod, "makes"))

    kg = KG.build(ids, labels, types, facts)
    return World(kg=kg, questions=tuple(_questions(kg, n_questions, gen)), seed=seed)


def _questions(kg: KG, count: int, gen: np.random.Generator) -> list[Question]:
    out_by: dict[int, list[tuple[str, int]]] = {i: [] for i in range(kg.n)}
    in_by: dict[int, list[tuple[str, int]]] = {i: [] for i in range(kg.n)}
    for f in kg.facts:
        out_by[f.s].append((f.rel, f.o))
        in_by[f.o].append((f.rel, f.s))

    def walk(start: int, hops: int) -> list[tuple[int, str, int]] | None:
        path: list[tuple[int, str, int]] = []
        cur, seen = start, {start}
        for _ in range(hops):
            options = [(r, o, True) for r, o in out_by[cur]] + [(r, s, False) for r, s in in_by[cur]]
            options = [x for x in options if x[1] not in seen]
            if not options:
                return None
            rel, nxt, forward = options[int(gen.integers(len(options)))]
            path.append((cur, rel, nxt) if forward else (nxt, rel, cur))
            seen.add(nxt)
            cur = nxt
        return path

    def phrase(start: int, path: list[tuple[int, str, int]]) -> str:
        steps = " then ".join(r.replace("_", " ") for _, r, _ in path)
        return f"Starting from {kg.names[start]}, follow {steps}."

    questions: list[Question] = []
    attempts = 0
    while len(questions) < count and attempts < count * 50:
        attempts += 1
        compare = gen.random() < 0.2
        hops = int(gen.integers(1, 4)) if not compare else 2
        a = int(gen.integers(kg.n))
        pa = walk(a, hops)
        if pa is None:
            continue
        query = [a]
        support = list(pa)
        text = phrase(a, pa)
        if compare:
            b = int(gen.integers(kg.n))
            pb = walk(b, hops) if b != a and kg.types[b] == kg.types[a] else None
            if pb is None:
                continue
            query.append(b)
            support += [f for f in pb if f not in support]
            text = f"Compare: {text} And {phrase(b, pb)}"
        questions.append(
            Question(
                qid=f"q{len(questions):04d}",
                text=text,
                query=tuple(kg.ids[i] for i in query),
                support=tuple((kg.ids[s], r, kg.ids[o]) for s, r, o in support),
                hops=hops,
            )
        )
    return questions


def world_summary(world: World) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    for t in world.kg.types:
        kinds[t] = kinds.get(t, 0) + 1
    return {
        "entities": world.kg.n,
        "facts": len(world.kg.facts),
        "types": kinds,
        "questions": len(world.questions),
    }
