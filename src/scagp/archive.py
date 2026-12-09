"""The ``.kgt`` knowledge-graph tile archive (format version 1; see docs/KGT_FORMAT.md).

One static, append-only file that clients read with HTTP range requests::

    header   32 B   magic "KGT1", u16 format version, u16 flags, 24 reserved bytes        (written once)
    then, per version:
    blocks          gzip JSON: family bundles and locator pages, content-addressed (a block already
                    in the file is never written again; its earlier copy is shared)
    meta            gzip JSON: level sizes, the top records, locator page entries, the version list
    directory       entries of 33 B: level u8, cluster u32, offset u64, length u32, sha256[:16]
                    (bundles keyed by their element; locator pages keyed (255, page))
    trailer  64 B   magic "KGTV", version u32, directory offset u64, directory length u32, entry
                    count u32, meta offset u64, meta length u32, previous trailer offset u64,
                    sha256(meta)[:16], 4 reserved bytes

All integers are little-endian. The newest trailer is always the last 64 bytes. A reader fetches the header
(its Content-Range reveals the file size), the trailer, the meta block (checked against the trailer), then
only the blocks it needs, each checked against the entry its parent record (or the meta) gave: the bundles
form a Merkle tree, so the directory is not needed for reading. It is kept for tools and version history.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scagp.budget import Cutter
from scagp.tiles import (
    TileKey,
    base_meta,
    build_records,
    canonical_json,
    family,
    locator_pages,
    top_keys,
)

MAGIC = b"KGT1"
TRAILER_MAGIC = b"KGTV"
FORMAT_VERSION = 1
LOCATOR_LEVEL = 255
HEADER = struct.Struct("<4sHH24s")
ENTRY = struct.Struct("<BIQI16s")
TRAILER = struct.Struct("<4sIQIIQIQ16s4s")
if HEADER.size != 32 or ENTRY.size != 33 or TRAILER.size != 64:
    raise ImportError("struct layout of the archive format changed")


class ArchiveError(ValueError):
    """The file is not a valid archive, or a block failed its hash."""


@dataclass(frozen=True)
class Entry:
    level: int
    cluster: int
    offset: int
    length: int
    digest: bytes

    def ref(self) -> list[Any]:
        """The ``[offset, length, sha256 prefix hex]`` triple stored in records and the meta."""
        return [self.offset, self.length, self.digest.hex()]


@dataclass(frozen=True)
class Trailer:
    version: int
    dir_offset: int
    dir_length: int
    count: int
    meta_offset: int
    meta_length: int
    prev: int
    digest: bytes
    offset: int


@dataclass
class AppendResult:
    version: int
    blocks: int
    new_blocks: int
    bytes_added: int
    size: int
    meta_length: int = 0


def compress(data: bytes) -> bytes:
    """Deterministic gzip (no timestamp, no file name)."""
    return gzip.compress(data, compresslevel=9, mtime=0)


def digest16(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()[:16]


def decode(blob: bytes) -> Any:
    return json.loads(gzip.decompress(blob).decode("utf-8"))


def _parse_trailer(raw: bytes, offset: int) -> Trailer:
    magic, version, d_off, d_len, count, m_off, m_len, prev, dig, _ = TRAILER.unpack(raw)
    if magic != TRAILER_MAGIC:
        raise ArchiveError("bad trailer magic")
    return Trailer(version, d_off, d_len, count, m_off, m_len, prev, dig, offset)


@dataclass
class Archive:
    """A read view of an archive file (all versions), verifying every block it returns."""

    data: bytes
    trailers: list[Trailer] = field(default_factory=list)

    @staticmethod
    def open(path: Path) -> Archive:
        return Archive.from_bytes(path.read_bytes())

    @staticmethod
    def from_bytes(data: bytes) -> Archive:
        if len(data) < HEADER.size + TRAILER.size:
            raise ArchiveError("file too short")
        magic, fmt, _flags, _ = HEADER.unpack_from(data, 0)
        if magic != MAGIC:
            raise ArchiveError("not a KGT1 archive")
        if fmt != FORMAT_VERSION:
            raise ArchiveError(f"unsupported format version {fmt}")
        trailers: list[Trailer] = []
        off = len(data) - TRAILER.size
        while True:
            t = _parse_trailer(data[off : off + TRAILER.size], off)
            trailers.append(t)
            if t.prev == 0:
                break
            if not HEADER.size <= t.prev < off:
                raise ArchiveError("bad previous-trailer pointer")
            off = t.prev
        trailers.reverse()
        return Archive(data=data, trailers=trailers)

    @property
    def latest(self) -> int:
        return self.trailers[-1].version

    def trailer(self, as_of: int | None = None) -> Trailer:
        if as_of is None:
            return self.trailers[-1]
        for t in self.trailers:
            if t.version == as_of:
                return t
        raise ArchiveError(f"no version {as_of}")

    def meta(self, as_of: int | None = None) -> dict[str, Any]:
        t = self.trailer(as_of)
        blob = self.data[t.meta_offset : t.meta_offset + t.meta_length]
        if len(blob) != t.meta_length or digest16(blob) != t.digest:
            raise ArchiveError("meta failed its hash")
        doc = decode(blob)
        if not isinstance(doc, dict):
            raise ArchiveError("meta must be a JSON object")
        return doc

    def directory(self, as_of: int | None = None) -> dict[TileKey, Entry]:
        t = self.trailer(as_of)
        block = self.data[t.dir_offset : t.dir_offset + t.dir_length]
        if len(block) != t.count * ENTRY.size:
            raise ArchiveError("directory length does not match its entry count")
        out: dict[TileKey, Entry] = {}
        for i in range(t.count):
            level, cluster, offset, length, dig = ENTRY.unpack_from(block, i * ENTRY.size)
            out[(level, cluster)] = Entry(level, cluster, offset, length, dig)
        return out

    def block(self, ref: list[Any]) -> Any:
        """Read and verify the block an ``[offset, length, sha hex]`` reference points to."""
        offset, length, hexdig = int(ref[0]), int(ref[1]), str(ref[2])
        blob = self.data[offset : offset + length]
        if len(blob) != length or digest16(blob).hex() != hexdig:
            raise ArchiveError(f"block at {offset} failed its hash")
        return decode(blob)

    def records(self, as_of: int | None = None) -> dict[TileKey, dict[str, Any]]:
        """Every record of a version, walking the Merkle tree from the top and verifying each bundle."""
        meta = self.meta(as_of)
        out: dict[TileKey, dict[str, Any]] = {}
        stack = list(meta["top"])
        while stack:
            rec = stack.pop()
            out[(int(rec["l"]), int(rec["c"]))] = rec
            if "b" in rec:
                stack.extend(self.block(rec["b"])["kids"])
        return out

    def locate(self, entity: int, as_of: int | None = None) -> list[int]:
        """Ancestor cluster ids of ``entity`` at levels 1..top (from its locator page)."""
        meta = self.meta(as_of)
        page = self.block(meta["loc"][entity // int(meta["page"])])
        chains: list[list[int]] = page["chains"]
        return chains[entity % int(meta["page"])]


def strip_refs(records: dict[TileKey, dict[str, Any]]) -> dict[TileKey, dict[str, Any]]:
    """Records without their bundle references (to compare content across archives)."""
    return {k: {f: v for f, v in r.items() if f != "b"} for k, r in records.items()}


def append_version(
    path: Path, cutter: Cutter, label: str = "", *, strip_chains: bool = False
) -> AppendResult:
    """Append one version of ``cutter``'s hierarchy (creating the file when needed).

    Blocks already in the file are shared, not rewritten, so appending an unchanged graph adds only a meta
    block, a directory and a trailer. ``strip_chains`` empties the edges' partial chains: such an archive
    cannot be read correctly, and exists only to measure how much of the churn between versions the chains
    cause.
    """
    existing = path.read_bytes() if path.exists() else b""
    known: dict[bytes, tuple[int, int]] = {}
    prev_off = 0
    version = 1
    versions: list[dict[str, Any]] = []
    if existing:
        arc = Archive.from_bytes(existing)
        for t in arc.trailers:
            for e in arc.directory(t.version).values():
                known[e.digest] = (e.offset, e.length)
        prev_off = arc.trailers[-1].offset
        version = arc.latest + 1
        versions = list(arc.meta().get("versions", []))
    out = bytearray(existing or HEADER.pack(MAGIC, FORMAT_VERSION, 0, b"\0" * 24))
    entries: list[Entry] = []
    new_blocks = 0

    def put(level: int, cluster: int, doc: Any) -> Entry:
        nonlocal new_blocks
        blob = compress(canonical_json(doc))
        dig = digest16(blob)
        if dig not in known:
            known[dig] = (len(out), len(blob))
            out.extend(blob)
            new_blocks += 1
        off, length = known[dig]
        entry = Entry(level, cluster, off, length, dig)
        entries.append(entry)
        return entry

    records = build_records(cutter)
    if strip_chains:
        for rec in records.values():
            rec["e"] = [[x, w, []] for x, w, _ in rec["e"]]
    kids_of = family(cutter)
    # children are always at lower levels, so writing bundles level by level fills every child's "b" first
    for key in sorted(kids_of):
        kids = [records[k] for k in kids_of[key]]
        records[key] = {
            **records[key],
            "b": put(key[0], key[1], {"l": key[0], "c": key[1], "kids": kids}).ref(),
        }
    loc = [
        put(LOCATOR_LEVEL, p, {"p": p, "chains": page}).ref()
        for p, page in enumerate(locator_pages(cutter.hier))
    ]
    if versions:
        versions[-1] = {**versions[-1], "trailer": prev_off}
    versions.append({"version": version, "label": label, "trailer": None})
    entries.sort(key=lambda e: (e.level, e.cluster))
    directory = b"".join(ENTRY.pack(e.level, e.cluster, e.offset, e.length, e.digest) for e in entries)
    meta_doc = {
        **base_meta(cutter),
        "top": [records[k] for k in top_keys(cutter)],
        "loc": loc,
        "version": version,
        "label": label,
        "versions": versions,
        "directory_sha256": hashlib.sha256(directory).hexdigest(),
    }
    meta_blob = compress(canonical_json(meta_doc))
    meta_off = len(out)
    out += meta_blob
    dir_off = len(out)
    out += directory
    out += TRAILER.pack(
        TRAILER_MAGIC,
        version,
        dir_off,
        len(directory),
        len(entries),
        meta_off,
        len(meta_blob),
        prev_off,
        digest16(meta_blob),
        b"\0" * 4,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(bytes(out))
    tmp.replace(path)
    return AppendResult(
        version=version,
        blocks=len(entries),
        new_blocks=new_blocks,
        bytes_added=len(out) - len(existing),
        size=len(out),
        meta_length=len(meta_blob),
    )


def write_archive(path: Path, cutter: Cutter, label: str = "") -> AppendResult:
    """Write a fresh single-version archive for ``cutter``'s hierarchy (replacing ``path``)."""
    if path.exists():
        path.unlink()
    return append_version(path, cutter, label)
