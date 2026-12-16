import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def archived_source(version="v0.2.0"):
    if version != "v0.2.0":
        raise ValueError("Unsupported historical source version")
    folder = ROOT / "qnai/archives" / version
    metadata = json.loads((folder / "manifest.json").read_text())
    path = folder / "source.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["archive_sha256"]:
        raise ValueError("Historical source archive hash mismatch")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(metadata["files"]):
            raise ValueError("Historical source archive entries differ from its manifest")
        files = {name: archive.read(name) for name in archive.namelist()}
    for name, content in files.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid historical source path")
        if hashlib.sha256(content).hexdigest() != metadata["files"][name]:
            raise ValueError("Historical source file hash mismatch")
    return files


def extract_source(destination, version="v0.2.0"):
    destination = Path(destination)
    for name, content in archived_source(version).items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
