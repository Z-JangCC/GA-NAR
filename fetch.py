"""Restore named experimental archives and verify the compressed and extracted files."""
import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVES = json.loads((ROOT / "archives.json").read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def restore(name, cache):
    entry = ARCHIVES[name]
    path = cache / entry["file"]
    if not path.exists():
        url = "https://github.com/Z-JangCC/GA-NAR/releases/download/" + entry.get("tag", "response-data") + "/" + path.name
        partial = path.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "4", "-C", "-", "-o", str(partial), url], check=True)
        if digest(partial) != entry["sha256"]:
            raise ValueError(f"Invalid download: {partial}")
        partial.replace(path)
    elif digest(path) != entry["sha256"]:
        raise ValueError(f"Unexpected checksum: {path}")
    with zipfile.ZipFile(path) as archive:
        for source, (relative, expected) in entry["members"].items():
            target = (ROOT / relative).resolve()
            if not target.is_relative_to(ROOT):
                raise ValueError(relative)
            if target.exists():
                if digest(target) != expected:
                    raise FileExistsError(f"Preserving modified file: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".partial")
            with archive.open(source) as stream, temp.open("wb") as output:
                shutil.copyfileobj(stream, output)
            if digest(temp) != expected:
                raise ValueError(f"Invalid member: {source}")
            temp.replace(target)
    print(f"{name}: {len(entry['members'])} verified files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=["all", *ARCHIVES])
    parser.add_argument("--cache", type=Path, default=ROOT / ".downloads")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    for group in ARCHIVES if "all" in args.groups else args.groups:
        restore(group, args.cache)
