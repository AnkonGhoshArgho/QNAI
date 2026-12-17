from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import platform

from qnli_v3.planner import _write_json


def circuit_sources(hashes):
    return {name: value for name, value in hashes.items()
            if name.startswith("qnli_v3/") or name in
            ("qnai/counting.py", "requirements.lock", "pyproject.toml")}


def circuit_runtime():
    return dict(python=platform.python_version(), **{name: version(name)
        for name in ("qiskit", "numpy", "scipy", "mpmath")})


class ProfileCache:
    def __init__(self, path, *, hashes, records_id, workload_id, memory, epsilon):
        from .crossover import fingerprint
        self.path = Path(path)
        self.context = dict(format="qnai.circuit_profile_cache.v1", circuit_sources=circuit_sources(hashes),
            runtime=circuit_runtime(), records=records_id, workload=workload_id, memory=memory, epsilon=epsilon)
        self.context_id = fingerprint(self.context)
        self.hits, self.misses = 0, 0

    def identity(self, snapshot, operation):
        from .crossover import fingerprint
        frozen = dict(root=snapshot.root.to_dict(), height=snapshot.height,
            path_widths=snapshot.path_widths, operation=operation)
        return fingerprint(frozen)

    def _path(self, snapshot, operation):
        return self.path / self.context_id / self.identity(snapshot, operation) / f"{operation}.json"

    def load(self, snapshot, operation):
        from .crossover import fingerprint
        path = self._path(snapshot, operation)
        if not path.exists():
            self.misses += 1
            return None
        saved = json.loads(path.read_text())
        checksum = saved.pop("checksum", None)
        if checksum != fingerprint(saved) or saved.get("context") != self.context or saved.get("circuit") != self.identity(snapshot, operation) or saved.get("operation") != operation:
            raise ValueError("Refusing an incompatible or corrupted circuit-profile cache")
        profile = deepcopy(saved["profile"])
        profile["cache_source"] = "matched_frozen_circuit"
        profile["query_metadata"]["snapshot_hash"] = snapshot.snapshot_hash
        self.hits += 1
        return profile

    def save(self, snapshot, operation, profile, *, provenance=None):
        from .crossover import fingerprint
        saved = dict(context=self.context, circuit=self.identity(snapshot, operation),
            operation=operation, profile=profile, provenance=provenance)
        saved["checksum"] = fingerprint(saved)
        path = self._path(snapshot, operation)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, saved)
