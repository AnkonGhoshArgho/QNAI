import hashlib
from pathlib import Path
import struct

import numpy as np

from .model import Records


SOURCES = {
    "books_200M_uint32": (200_000_000, 32, "9f3e578671e5c0348cdddc9c68946770", "5YTV8K"),
    "fb_200M_uint64": (200_000_000, 64, "3b0f820caa0d62150e87ce94ec989978", "EATHF7"),
    "wiki_ts_200M_uint64": (200_000_000, 64, "4f1402b1c476d67f77d2da4955432f7d", "SVN8PI"),
    "osm_cellids_800M_uint64": (800_000_000, 64, "70670bf41196b9591e07d0128a281b9a", None),
}


_VERIFIED = object()


def _identity(path):
    status = path.stat()
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


class VerifiedSource(dict):
    def __init__(self, metadata, path, identity, token):
        if token is not _VERIFIED:
            raise ValueError("Source verification is created by verify_source")
        super().__init__(metadata)
        self.path, self.identity = path, identity


def verify_source(path, name):
    if name not in SOURCES:
        raise ValueError("Unsupported real SOSD source")
    path = Path(path).resolve()
    identity = _identity(path)
    count, width, official_md5, persistent = SOURCES[name]
    md5, sha256 = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as stream:
        header = stream.read(8)
        if len(header) != 8 or struct.unpack("<Q", header)[0] != count:
            raise ValueError("The official SOSD source record header does not match its declared identity")
        if path.stat().st_size != 8 + count * (width // 8):
            raise ValueError("SOSD source byte size does not match its declared identity")
        md5.update(header)
        sha256.update(header)
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    if md5.hexdigest() != official_md5:
        raise ValueError("SOSD source does not match the official checksum")
    if _identity(path) != identity:
        raise ValueError("SOSD source changed during checksum verification")
    source_url = ("https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/JGVF9A/" + persistent
                  if persistent else "https://www.dropbox.com/s/j1d4ufn4fyb4po2/osm_cellids_800M_uint64.zst?dl=1")
    metadata = {"dataset": name, "source_records": count, "native_key_width": width,
            "source_md5": official_md5, "source_sha256": sha256.hexdigest(),
            "source_bytes": path.stat().st_size, "checksum_verified": True,
            "source_url": source_url, "checksum_reference": "https://github.com/learnedsystems/SOSD/blob/master/scripts/download.sh"}
    return VerifiedSource(metadata, path, identity, _VERIFIED)


def sample_source(path, count, seed=42, name=None, source=None):
    path = Path(path).resolve()
    name = name or path.name
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("Sample count must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Sample seed must be a nonnegative integer")
    source = verify_source(path, name) if source is None else source
    if not isinstance(source, VerifiedSource) or source.path != path or source.identity != _identity(path):
        raise ValueError("Cached verification does not identify the unchanged source file")
    if name not in SOURCES or (source.get("source_records"), source.get("native_key_width"), source.get("source_md5")) != SOURCES[name][:3]:
        raise ValueError("Cached verification disagrees with the official source")
    if source.get("dataset") != name or not source.get("checksum_verified"):
        raise ValueError("A verified matching source identity is required")
    if count > source["source_records"]:
        raise ValueError("Sample count exceeds the verified source")
    width = source["native_key_width"]
    raw = np.memmap(path, dtype=f"<u{width // 8}", offset=8, mode="r", shape=(source["source_records"],))
    ordinals = np.sort(np.random.default_rng(seed).choice(source["source_records"], count, replace=False))
    records = Records(tuple(map(int, raw[ordinals])), tuple(map(int, ordinals)), width, 32)
    if _identity(path) != source.identity:
        raise ValueError("SOSD source changed while sampling")
    provenance = dict(source, sample_records=count, sample_seed=seed,
                      sampling="uniform source ordinals without replacement; preserved source order",
                      key_transform="NONE", payload="source ordinal encoded as uint32",
                      evidence_scope="verified real-data subset; full-source execution is a separate experiment")
    return records, provenance
