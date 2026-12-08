"""Extractive summaries: every super-node gets a one-line description built from its members and links.

A summary lists the member types, the dominant ``relation target`` pair among the members' outgoing facts
(for example "mostly located_in Lyon"), the top members by degree centrality ("key: ...") and the dominant
relation types. It links to its children (the super-nodes one level down) and, through them, to every member.
Entities (and super-nodes of a single entity) are rendered as entity lines listing their outgoing facts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from scagp.graph import KG
from scagp.hierarchy import Hierarchy

KEY_MEMBERS = 3
TOP_RELATIONS = 2

_PLURAL = {"city": "cities", "company": "companies", "person": "people", "product": "products"}


def plural(kind: str, count: int) -> str:
    if count == 1:
        return kind
    return _PLURAL.get(kind, f"{kind}s")


def element_id(hier: Hierarchy, level: int, node: int) -> str:
    """Stable textual id of a super-node: ``S<level>.<cluster id>``; entities use their name."""
    lv = hier.levels[level]
    if level == 0 or int(lv.size[node]) == 1:
        return hier.kg.names[int(lv.cluster_ids[node])]
    return f"S{level}.{int(lv.cluster_ids[node])}"


@dataclass(frozen=True)
class Summary:
    level: int
    node: int
    cluster_id: int
    size: int
    sid: str
    text: str
    key: tuple[str, ...]
    children: tuple[int, ...]


def entity_line(kg: KG, leaf: int, out_facts: list[list[tuple[str, int]]]) -> str:
    """``Name: type; rel A, B; rel2 C`` (outgoing facts only, so each fact appears on exactly one line)."""
    groups: dict[str, list[str]] = {}
    for rel, o in out_facts[leaf]:
        groups.setdefault(rel, []).append(kg.names[o])
    parts = [kg.types[leaf]] + [f"{rel} {', '.join(names)}" for rel, names in groups.items()]
    return yaml_item(kg.names[leaf], "; ".join(parts))


def yaml_item(key: str, value: str) -> str:
    """A YAML list item ``- key: value`` with both sides quoted only when plain style would not parse."""
    return f"- {_scalar(key)}: {_scalar(value)}"


_SPECIAL_START = set("-?:,[]{}#&*!|>'\"%@`")


def _scalar(text: str) -> str:
    plain = (
        text
        and text == text.strip()
        and text[0] not in _SPECIAL_START
        and ": " not in text
        and " #" not in text
        and not text.endswith(":")
        and text.lower() not in {"yes", "no", "true", "false", "null", "on", "off", "~"}
        and not _looks_numeric(text)
    )
    if plain:
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _looks_numeric(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


class Summariser:
    """Computes summaries and entity lines for one hierarchy (cached)."""

    def __init__(self, hier: Hierarchy) -> None:
        self.hier = hier
        kg = hier.kg
        self.kg = kg
        self.degree = kg.degrees()
        self.out_facts: list[list[tuple[str, int]]] = [[] for _ in range(kg.n)]
        for f in kg.facts:
            self.out_facts[f.s].append((f.rel, f.o))
        self._cache: dict[tuple[int, int], str] = {}
        self._summaries: dict[tuple[int, int], Summary] = {}

    def line(self, level: int, node: int) -> str:
        """The context line of a super-node (or entity line when it holds a single entity)."""
        key = (level, node)
        if key not in self._cache:
            lv = self.hier.levels[level]
            if level == 0 or int(lv.size[node]) == 1:
                self._cache[key] = entity_line(self.kg, int(lv.cluster_ids[node]), self.out_facts)
            else:
                s = self.summary(level, node)
                self._cache[key] = yaml_item(s.sid, s.text)
        return self._cache[key]

    def summary(self, level: int, node: int) -> Summary:
        key = (level, node)
        if key in self._summaries:
            return self._summaries[key]
        hier, kg = self.hier, self.kg
        lv = hier.levels[level]
        members = hier.members(level, node)
        kinds = Counter(kg.types[m] for m in members)
        kind_parts = [f"{c} {plural(k, c)}" for k, c in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))]
        if len(kind_parts) > 2:
            rest = sum(c for _, c in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))[2:])
            kind_text = f"{kind_parts[0]}, {kind_parts[1]} and {rest} more"
        else:
            kind_text = " and ".join(kind_parts)
        targets: Counter[tuple[str, int]] = Counter()
        rels: Counter[str] = Counter()
        subjects: Counter[str] = Counter()
        for m in members:
            seen_rel: set[str] = set()
            for rel, o in self.out_facts[m]:
                targets[(rel, o)] += 1
                rels[rel] += 1
                seen_rel.add(rel)
            for rel in seen_rel:
                subjects[rel] += 1
        phrases = [kind_text]
        if targets:
            (rel, o), count = min(targets.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
            if count >= 2:
                share = count / max(1, subjects[rel])
                adverb = "mostly" if share >= 0.5 else "often"
                phrases.append(f"{adverb} {rel} {kg.names[o]}")
        key_members = sorted(members, key=lambda m: (-int(self.degree[m]), m))[:KEY_MEMBERS]
        key_names = tuple(kg.names[m] for m in key_members)
        top_rels = [r for r, _ in sorted(rels.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_RELATIONS]]
        text = ", ".join(phrases) + f"; key: {', '.join(key_names)}"
        if top_rels:
            text += f"; links: {', '.join(top_rels)}"
        summ = Summary(
            level=level,
            node=node,
            cluster_id=int(lv.cluster_ids[node]),
            size=len(members),
            sid=element_id(hier, level, node),
            text=text,
            key=key_names,
            children=tuple(int(hier.levels[level - 1].cluster_ids[c]) for c in lv.children[node])
            if level > 0
            else (),
        )
        self._summaries[key] = summ
        return summ
