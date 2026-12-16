import argparse
import hashlib
import json
from pathlib import Path
import sys
import os
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qnli_v3.execution import rebuild_query
from qnli_v3.model import Snapshot
from qnli_v3.planner import _write_json
from qnli_v3.resources import native_compile


def replay(folder, operation="both"):
    folder = Path(folder).resolve()
    hashes = None
    for parent in (folder, *folder.parents):
        path = parent / "provenance.json"
        if path.exists():
            hashes = json.loads(path.read_text()).get("source_hashes")
            if not isinstance(hashes, dict) or not hashes:
                raise ValueError("Frozen replay requires nonempty source provenance")
            for name, digest in hashes.items():
                if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                    raise ValueError("Implementation differs from the frozen candidate")
            break
    if hashes is None:
        raise ValueError("Frozen replay requires source provenance")
    result = json.loads((folder / "result.json").read_text())
    snapshot = Snapshot.load(folder / "snapshot.json")
    if result["status"] != "CERTIFIED_FEASIBLE" or snapshot.snapshot_hash != result["snapshot_hash"]:
        raise ValueError("A completed matching snapshot/result is required")
    operations = list(result["operations"]) if operation == "both" else [operation]
    output = {"snapshot_hash": snapshot.snapshot_hash, "source_verification": "VERIFIED",
              "source_hashes": hashes, "operations": {}}
    for name in operations:
        if name not in result["operations"]:
            raise ValueError("Operation was not compiled in the frozen workload")
        expected = result["operations"][name]
        query = rebuild_query(snapshot, result, name)
        _, actual = native_compile(query.circuit, epsilon=expected["synthesis_epsilon_target"],
            max_gates=None, max_logical_gates=None, rotation_catalog=expected["rotation_catalog"])
        fields = ("logical_qubits", "logical_gates", "logical_operations", "native_gates",
                  "native_operations", "t_depth", "circuit_depth")
        if any(actual[field] != expected[field] for field in fields) or query.metadata != expected["query_metadata"]:
            raise ValueError("Replayed circuit differs from the frozen resource record")
        output["operations"][name] = dict(status="IDENTICAL_RESOURCES_AND_QUERY_METADATA",
            native_gates=actual["native_gates"], qubits=actual["logical_qubits"])
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--operation", choices=["point", "range", "both"], default="both")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-version", choices=["current", "v0.2.0"], default="current")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        raise ValueError("Replay output must be a new file")
    if args.source_version != "current":
        from qnai.historical import extract_source
        with tempfile.TemporaryDirectory(prefix="qnai-historical-replay-") as folder:
            extract_source(folder, args.source_version)
            command = [sys.executable, str(Path(folder) / "scripts/replay_candidate.py"),
                       "--candidate", str(args.candidate.resolve()), "--operation", args.operation]
            if args.output is not None:
                command.extend(("--output", str(args.output.resolve())))
            subprocess.run(command, check=True, cwd=folder,
                           env=dict(os.environ, PYTHONPATH=folder, PYTHONNOUSERSITE="1"))
        return
    output = replay(args.candidate, args.operation)
    if args.output is not None:
        _write_json(args.output, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
