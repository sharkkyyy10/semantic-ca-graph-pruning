# Semantic CA Graph Pruning

> One graph, every level of detail.

**Live:** https://semantic-ca-graph-pruning.shantpaulchanditala.workers.dev · **Format:** [docs/KGT_FORMAT.md](docs/KGT_FORMAT.md)

A knowledge graph is coarsened, level after level, by a cellular-automaton update: every node adopts the
cluster of the neighbours whose Weisfeiler–Lehman (WL) signatures look like its own. Every super-node keeps an
extractive summary linked to its members. A retrieval system asks for "the graph at 400 tokens around entity
X" and gets a mixed-resolution cut: full entity lines near X, summaries far away. The whole hierarchy ships as
one static file of tiles (`.kgt`) that clients read with HTTP range requests from free static hosting, with no
query server.

![The demo: the newest version (610 entities) of the 600-entity seed world, as nested super-nodes](site/public/og.png)

## Quickstart

```bash
bash scripts/setup.sh                                  # Python venv, site dependencies, Chromium
.venv/bin/scagp world --out data/world                 # a seeded synthetic world (600 entities)
.venv/bin/scagp build data/world/graph.json --out data/hierarchy.pkl
.venv/bin/scagp view data/hierarchy.pkl --budget 400 --query "Where does Box Hesnuth work?"
```

`view` prints YAML: the query entity's line first, then the lines with the most personalised PageRank mass per
token. Without a query it prints the finest whole level that fits.

## How it works

1. **WL signatures** (`wl.py`). Colours start from entity types and are refined twice with the sorted
   multiset of (relation, direction, neighbour colour). A node's signature is a 512-bin hashed histogram of the
   colours within two hops, each distance shell normalised and weighted 2<sup>−d</sup>.
2. **The automaton** (`coarsen.py`). Each node takes a vote among nodes within two hops whose cosine
   similarity is at least σ, weighted by similarity, and adopts the winning label only if it is smaller than
   its own. Labels never increase, so the synchronous update cannot fall into the label-swapping two-cycle of
   plain label propagation; it stops at a fixed point or after 10 sweeps. A cluster admits at most eight
   members per level, strongest votes first.
3. **Levels** (`hierarchy.py`). σ steps down 0.9, 0.8, … 0; a pass that removes less than a tenth of the nodes
   is not kept. Each super-node's summary lists its member types, its dominant relation target ("mostly
   located_in Lyon"), its key members by degree and its links (`summary.py`).
4. **The cut** (`budget.py`). The frontier starts at the top level, opens the path to every query entity,
   then opens the super-node with the most personalised PageRank mass on the frontier graph, one expansion per
   four tokens of budget. Lines are packed by mass per character until the budget is full.
5. **Tiles** (`tiles.py`, `archive.py`, `site/src/kgt/reader.ts`). A super-node's bundle holds its children's
   records, and each record holds its own bundle's offset and hash, so the archive is a Merkle tree. Given the
   query entities' indices, a client reads the header, trailer and meta, then one bundle per expansion.

## Results

All numbers below come from committed files: `results/mbb.json` (`scagp bench --full`, `runtime_seconds`
1388.9), `results/scaling.json` (`scagp scale`) and `results/versions.json` (`scagp churn`).

**Task.** 500 questions on a seeded world of 2,000 entities and 4,360 facts (people, companies, cities,
products). Each question follows one to three relations from a named entity; its gold support is the facts
on that path. A fact counts as supported only when its subject's entity line is in the context (summaries
never count). Answer-support recall by token budget (95% bootstrap intervals are in the MBB file):

| Method | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| Ours (WL), mixed cut | 0.5427 | 0.7595 | 0.8837 | 0.9633 | 0.9947 | 1.0000 |
| Ours + identity, mixed cut | 0.5805 | 0.7663 | 0.8818 | 0.9628 | 0.9947 | 1.0000 |
| Ours, one level | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0030 |
| Leiden hierarchy, same cut | 0.5805 | 0.7647 | 0.8818 | 0.9628 | 0.9947 | 1.0000 |
| Random similarity, same cut | 0.6063 | 0.7722 | 0.8835 | 0.9638 | 0.9947 | 1.0000 |
| Random cut | 0.0000 | 0.0000 | 0.0050 | 0.0077 | 0.0173 | 0.0328 |
| Flat PPR, whole graph | 0.5805 | 0.7633 | 0.8818 | 0.9628 | 0.9947 | 1.0000 |

**What this says.**

* **At 64 tokens the WL hierarchy is the weakest mixed cut.** Ours: 0.5427 (interval 0.5113 to 0.5718).
  Leiden and flat PPR: 0.5805 (intervals 0.5497 to 0.6103 and 0.5488 to 0.6102, which overlap ours). Our own
  automaton on *random* pair similarities: 0.6063 (0.5740 to 0.6378, clearly above ours).
* **From 256 tokens every mixed cut is within 0.002 of flat PPR**, and identical to it from 1,024 tokens.
* **No hierarchy shows a clear recall advantage over flat PPR**: their intervals overlap flat PPR's at every
  budget (random similarity is numerically higher, 0.6063 against 0.5805 at 64 tokens).
* **Our hypothesis for the 64-token gap is role similarity.** WL colours are structural, so the top levels
  group entities by role (in the demo, level 8 reads "369 people and 39 cities …", "98 companies and
  98 products …"). Blending hashed
  neighbour identities into the signature (weight 0.8, `IDENTITY_WEIGHT` in `eval.py`) raises recall at 64
  tokens to 0.5805 and the mean number of lines packed from 4.9 to 6.5. Why random similarities do better
  still is not explained by the committed results.
* **One uniform level is useless for questions** (0.000 to 0.003): its lines are summaries, which never
  support a fact.

**Bytes a client downloads** (mean per question, kB; `bytes_transferred`). Hierarchies are read from their
`.kgt` archive by range request: header, trailer and meta, one locator page per query entity, then one bundle
per expansion (the path to each query entity plus one expansion per four tokens). Flat PPR needs the whole
graph, 40.3 kB of gzipped JSON, in one request:

| Method | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| Ours (WL), mixed cut | 27.8 | 42.5 | 63.4 | 103.5 | 168.4 | 265.8 |
| Ours + identity, mixed cut | 17.7 | 25.2 | 41.3 | 71.9 | 126.5 | 221.3 |
| Leiden hierarchy, same cut | 13.2 | 20.1 | 34.0 | 61.3 | 114.2 | 215.3 |
| Random similarity, same cut | 21.7 | 32.9 | 53.5 | 91.8 | 155.2 | 256.6 |
| Flat PPR, whole graph | 40.3 | 40.3 | 40.3 | 40.3 | 40.3 | 40.3 |

On this 2,000-entity world our WL cut fetches less than the whole graph only at 64 tokens; the identity cut
at 64 and 128; the Leiden hierarchy, which tiles most compactly, through 256 tokens. The archives themselves
are 8.7 to 11.1 times the gzipped graph (353 to 449 kB; `reference_bytes`). Computing the cuts in Python for
all 500 questions took 368.7 s for our mixed cut against 7.2 s for flat PPR (`details.methods`).

**Scaling** (`results/scaling.json`, our WL hierarchy, 40 questions per world). The download grows much more
slowly than the graph, so tiles win once the graph is large compared with the budget:

| Entities | Whole graph | Archive | Tiles at 64 | Tiles at 256 | Tiles at 1024 |
|---|---|---|---|---|---|
| 1,000 | 20.4 kB | 206 kB | 22.8 kB (1.12×) | 50.1 kB (2.46×) | 127.0 kB (6.22×) |
| 4,000 | 83.1 kB | 916 kB | 35.6 kB (0.43×) | 80.9 kB (0.97×) | 215.9 kB (2.60×) |
| 16,000 | 349.9 kB | 4280 kB | 67.8 kB (0.19×) | 165.5 kB (0.47×) | 390.1 kB (1.11×) |

**Time travel** (`scagp append`, `scagp history`, the site's version slider). The archive is append-only and
content-addressed. Appending an unchanged graph adds no blocks; the new meta block, directory and trailer cost
7.5% to 8.7% of the first version. But the hope that storage grows with the change rather than with the graph
does not hold for this design. Bytes added by the second version, as a share of the first (`results/versions.json`,
2,000 entities; `evolve` moves people to another employer and adds newcomers):

| Hierarchy | no edit | 2 moved | 8 moved, 5 joined | 40 moved, 20 joined |
|---|---|---|---|---|
| Ours (WL) | 7.7% | 99.1% | 98.6% | 103.4% |
| Ours + identity | 8.7% | 74.1% | 86.6% | 95.3% |
| Leiden | 8.0% | 95.7% | 94.5% | 101.5% |
| Random similarity | 7.5% | 102.4% | 99.7% | 99.3% |

The diagnosis (also in `results/versions.json`) for two moves: the share of entities keeping their cluster is
0.996 at level 1 but as low as
0.315 higher up, and every record names its
neighbours' ancestors up to their common ancestor, so most bundles change. With those chains removed (an
unreadable archive, built only for the measurement) the growth is 38.5%.
An automaton restarted from the previous version's labels is the natural next step.

The sanity graphs coarsen down to one root (`sanity_levels`): karate 34 → 1 in 6 levels, Les Misérables
77 → 1 in 6, Florentine families 15 → 1 in 3.

The TypeScript cut that runs in the browser reproduces the Python cut exactly on twelve reference cuts (lines,
tokens and bundles fetched): `site/src/cut.test.ts` against `site/src/fixtures/cut-golden.json`.

## Honest limits

* The world is synthetic and the metric is support recall, not answer quality from a language model. Budgets
  from 64 to 2,048 tokens were measured.
* Tokens are estimated as characters divided by four, the programme's shared estimator.
* The `.kgt` reader needs `Range` support with `Content-Range`. Cloudflare's static assets ignore `Range`, so the
  edge worker cuts ranges itself; a server that ignores ranges still works but sends the whole file each time.
* Format version 1 has no name index: a client must already know the entity index of what it asks about.
* "No cost" means free-tier static hosting with no query server; a busy site would meet the host's request
  limits, and a cut costs one request per expansion.
* Novelty: we found no direct prior art for level-of-detail tiles of a knowledge graph used as a retrieval
  backend (manual searches in November 2026). This is a hypothesis, not a claim of priority, and we did not
  compare against GraphRAG's own pipeline, only against Leiden communities with our cut.

## Prior art

* [GraphRAG community summaries](https://arxiv.org/abs/2404.16130) (Leiden communities, summarised per level).
* Graph coarsening, for example [Loukas, Graph reduction with spectral and cut guarantees](https://arxiv.org/abs/1808.10650).
* Map vector tiles and [PMTiles](https://github.com/protomaps/PMTiles): single-file tiled archives on static hosting.
* [Weisfeiler–Lehman graph kernels](https://www.jmlr.org/papers/v12/shervashidze11a.html).
* Content-addressed storage (git) and versioned datasets, for the time-travel archive.

## Privacy

The site is static. It loads its own fonts, scripts and data from its own origin, sets no cookies and sends
nothing anywhere. Questions typed into the demo are resolved in the browser.

## Development

```bash
bash scripts/setup.sh    # once
bash scripts/check.sh    # the quality gate: lint, types, tests, quick benchmark, site build and e2e, deploy dry run
```

Regenerate the committed results and demo data:

```bash
.venv/bin/scagp bench --full --out results/mbb.json && cp results/mbb.json site/public/data/mbb.json
.venv/bin/scagp scale --out results/scaling.json
.venv/bin/scagp churn --out results/versions.json
.venv/bin/scagp export-demo --out site/public/data/hierarchy.json --golden site/src/fixtures/cut-golden.json
(cd site && node scripts/og.mjs)
```

`MOONSHOT=0` hides the time-travel commands; building the site with `VITE_MOONSHOT=0` hides the version
slider. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Cite with
[CITATION.cff](CITATION.cff). Licence: MIT.

Part of the Meaning Budget programme.
