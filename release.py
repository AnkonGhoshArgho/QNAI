import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files():
    paths = [ROOT / name for name in ("release.py", "README.md", "VALIDATION.md", "IMPLEMENTATION_PLAN.md", "COMPLETION_PLAN.md", "pyproject.toml", "requirements.lock", ".gitignore", "engine_release_manifest.json", "run_qnai.sh")]
    paths += list((ROOT / "qnai").glob("*.py"))
    paths += list((ROOT / "qnli_v3").glob("*.py"))
    paths += list((ROOT / "qnli_v3/phase_plans").glob("*.json"))
    paths += list((ROOT / "scripts").glob("*.py"))
    paths += list((ROOT / "tests").glob("*.py"))
    paths += [p for folder in ("reviews", "results") for p in (ROOT / folder).rglob("*")
              if p.is_file() and p.suffix in (".json", ".md", ".xml")]
    paths += [path for path in (ROOT / "docs").rglob("*") if path.is_file()]
    return sorted(paths)


def verify_evidence():
    original = json.loads((ROOT / "engine_release_manifest.json").read_text())["files"]
    frozen = {name: expected for name, expected in original.items()
              if name.startswith(("qnli_v3/", "tests/", "scripts/"))}
    for name, expected in frozen.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"The audited engine differs from its original release: {name}")
    for name in ("validation.xml", "standalone_validation.xml"):
        suites = list(ET.parse(ROOT / "results" / name).getroot())
        if not suites or not sum(int(suite.attrib.get("tests", 0)) for suite in suites):
            raise ValueError(f"The saved validation run contains no tests: {name}")
        for suite in suites:
            if any(int(suite.attrib.get(field, 0)) for field in ("errors", "failures", "skipped")):
                raise ValueError(f"The saved validation run is not clean: {name}")
    for path in [*(ROOT / "results").rglob("*.json"), *(ROOT / "reviews").rglob("*.json")]:
        evidence = json.loads(path.read_text())
        if not isinstance(evidence, dict):
            continue
        for field in ("source_sha256", "source_hashes"):
            hashes = evidence.get(field, {})
            if not isinstance(hashes, dict):
                continue
            for name, expected in hashes.items():
                if digest(ROOT / name) != expected:
                    raise ValueError(f"Evidence is stale: {path.relative_to(ROOT)} for {name}")
    for filename in ("coherent_default_witness.json", "coherent_default_native_certificate.json", "cuccaro_coherent_native_witness.json"):
        witness = json.loads((ROOT / "reviews" / filename).read_text())
        if witness["status"] != "PASS":
            raise ValueError(f"Review witness did not pass: {filename}")
        for name, expected in witness.get("source_sha256", {}).items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"Witness evidence is stale for {name}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verify_evidence()
    actual = {str(path.relative_to(ROOT)): digest(path) for path in files()}
    manifest = ROOT / "artifact_manifest.json"
    if args.write:
        manifest.write_text(json.dumps({"format": "qnai.release.v1", "files": actual}, indent=2, sort_keys=True) + "\n")
    else:
        expected = json.loads(manifest.read_text())["files"]
        if actual != expected:
            raise ValueError("Release files differ from the manifest")
    print(f"PASS: {len(actual)} release files and their evidence hashes verified")


if __name__ == "__main__":
    main()
