# KGT: knowledge-graph tiles, format version 1

A `.kgt` file holds every level of a coarsened knowledge graph in one static file. Clients read it with HTTP
range requests, so it can be served from any static host (or object storage) with no server code and no
database. A client that needs "the graph at 400 tokens around entity X" downloads a few kilobytes: the
records on the path to X and around it, not the graph.

The writer is `src/scagp/archive.py`; the reader is `site/src/kgt/reader.ts`. Both are tested against each
other through `site/public/data/hierarchy.kgt`.

## Layout

```
offset 0   header      32 B    written once
           blocks              gzip JSON, content-addressed          ┐
           meta                gzip JSON                             │ repeated for every version
           directory           count × 33 B                          │ (append-only)
           trailer     64 B                                          ┘
```

All integers are little-endian. "sha" means the first 16 bytes of the SHA-256 of the stored (compressed)
bytes. gzip is written with no timestamp and no file name, and JSON with sorted keys and no spaces, so equal
content always gives equal bytes and equal hashes.

### Header (32 bytes)

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `KGT1` |
| 4 | 2 | format version, `1` |
| 6 | 2 | flags, `0` |
| 8 | 24 | reserved, zero |

### Trailer (64 bytes, the last 64 bytes of the file for the newest version)

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `KGTV` |
| 4 | 4 | version number (1, 2, ...) |
| 8 | 8 | directory offset |
| 16 | 4 | directory length in bytes |
| 20 | 4 | directory entry count |
| 24 | 8 | meta offset |
| 32 | 4 | meta length |
| 36 | 8 | offset of the previous version's trailer (0 for the first) |
| 44 | 16 | sha of the meta block |
| 60 | 4 | reserved, zero |

### Directory entries (33 bytes each, sorted by level then cluster)

| offset | size | field |
|---|---|---|
| 0 | 1 | level (`255` for locator pages) |
| 1 | 4 | cluster id (page number for locator pages) |
| 5 | 8 | block offset |
| 13 | 4 | block length |
| 17 | 16 | block sha |

The directory lists every block of the version. Readers do not need it (see below); it is there for tools,
verification and version history.

## Blocks

**Records.** Every canonical element of the hierarchy (the lowest level holding a given member set) has a
record:

```json
{"l": 3, "c": 242, "n": 17, "u": 4, "line": "- S3.242: \"17 people, ...\"",
 "e": [[256, 4, [256]], [1301, 2, []]], "b": [123456, 410, "9f..."]}
```

| key | meaning |
|---|---|
| `l`, `c`, `n` | level, cluster id (smallest entity index inside), number of entities |
| `u` | highest level at which the same member set still exists; the element is `(lvl, c)` for `lvl` in `l..u` |
| `line` | the element's YAML context line |
| `e` | edges at level `l`: `[neighbour cluster id, fact count, partial chain]` |
| `b` | super-nodes only: `[offset, length, sha hex]` of the element's bundle |

The partial chain lists the neighbour's ancestor cluster ids at levels `l+1, l+2, ...` up to (not including)
the first level where the neighbour and the element share an ancestor. From the records of a frontier, a
client rebuilds the exact frontier graph: two frontier elements are linked by the number of facts between
their members, read from the record of the finer of the two.

**Bundles** hold the records of one super-node's children: `{"l": 3, "c": 242, "kids": [record, ...]}`.
Expanding a super-node is one range request. Because each record carries its bundle's sha, the bundles form a
Merkle tree under the meta block, and the meta block is checked against the trailer.

**Locator pages** hold, for 64 entities at a time, each entity's ancestor cluster ids at levels `1..top`:
`{"p": 2, "chains": [[...], ...]}`. Entity `x` is in page `x // 64` at position `x % 64`.

**Meta**:

```json
{"format": "kgt", "levels": [600, 454, ...], "entities": 600, "facts": 1328, "page": 64,
 "top": [record, ...], "loc": [[offset, length, sha hex], ...],
 "version": 2, "label": "...", "versions": [{"version": 1, "label": "...", "trailer": 125838},
 {"version": 2, "label": "...", "trailer": null}], "directory_sha256": "..."}
```

A version's own entry in `versions` has `trailer: null`, because its trailer is always the last 64 bytes of
the file when it is the newest version. Each append fills in the previous version's trailer offset.

## Reading

1. `Range: bytes=0-31`: the header. The response's `Content-Range` gives the file size.
2. The trailer, at `size - 64` (or at a `versions[].trailer` offset for an older version).
3. The meta block; check its sha against the trailer.
4. For a query entity `x`: its locator page, then walk down from `top`, fetching the bundle of each element on
   the path (one request each).
5. Expand further super-nodes as the cut asks, one bundle each. Every block is checked against the sha its
   parent gave; a truncated or tampered block is rejected.

Readers cache blocks by offset; versions share unchanged blocks, so the cache is shared too.

## Writing and versions

The writer appends. Blocks whose sha is already in the file are not written again: the new directory and the
new records point at the earlier copy. A parent's bundle embeds its children's offsets and hashes, so when a
part of the graph changes, only the bundles on the path from the change to the top are new. Appending an
unchanged graph adds no blocks at all, only a meta block, a directory and a trailer.

## Limits of version 1

* The meta block lists one reference per locator page (about 0.4 bytes per entity) and the top records.
* There is no name index: a client that knows only a name must already have resolved it to an entity index
  (the demo site ships the 600 names with its level view).
* Lines are stored as text, so entity names repeat inside bundles; gzip removes only part of that.
