"""Fetch the exact model/data subsets and stage the bundled upstream code.

    python -m pushwm.prepare
    python -m pushwm.prepare --all
    python -m pushwm.prepare --offline /path/to/release/assets --val
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BASE = "https://github.com/Hera714/PushWM/releases/download/v1.0.0/"
ASSETS = json.loads((HERE / "assets.json").read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matches(path, spec):
    return (path.is_file() and path.stat().st_size == spec["size"]
            and digest(path) == spec["sha256"])


def sources(root):
    """Keep DINO-WM's top-level imports isolated from the CLI package."""
    src = HERE.parent / "third_party"
    for lib in ("dino_wm", "dinov2"):
        folder = root / "repo/external" / lib
        for file in (src / lib).rglob("*"):
            if not file.is_file() or file.suffix != ".py":
                continue
            dst = folder / file.relative_to(src / lib)
            if dst.exists():
                if digest(file) != digest(dst):
                    raise FileExistsError(f"Upstream file differs: {dst}. Choose a new --root.")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dst)


def fetch(name, target, spec, offline=None):
    if matches(target, spec):
        return
    if target.exists():
        raise FileExistsError(f"Refusing to replace a different file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        item = Path(tmp) / name
        if offline:
            shutil.copyfile(offline / name, item)
        else:
            for attempt in range(3):
                try:
                    request = Request(BASE + name, headers={"User-Agent": "PushWM/1.0"})
                    with urlopen(request, timeout=120) as inp, item.open("wb") as out:
                        shutil.copyfileobj(inp, out, 1 << 20)
                    if not matches(item, spec):
                        raise OSError(f"Incomplete file or checksum mismatch: {name}")
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        if not matches(item, spec):
            raise ValueError(f"Invalid release asset: {name}")
        item.replace(target)


def extract(path, spec, root):
    """Only unpack verified data archives into the declared Push-T split."""
    with ZipFile(path) as src:
        names = src.namelist()
        if len(names) != len(set(names)) or len(names) != spec["members"]:
            raise ValueError(f"Unexpected archive contents: {path}")
        target = root / spec["path"]
        split = (target / "pusht_noise" / spec["category"]).resolve()
        for name in names:
            member = PurePosixPath(name)
            dest = target / member
            if (member.parts[:2] != ("pusht_noise", spec["category"])
                    or ".." in member.parts or "\\" in name
                    or not dest.resolve().is_relative_to(split)):
                raise ValueError(f"Unexpected member: {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with src.open(name) as f:
                blob = f.read()  # verifies CRC; largest individual tensor file is 176 MiB
            if dest.exists():
                if digest(dest) != sha256(blob).hexdigest():
                    raise FileExistsError(f"Different dataset file: {dest}")
                continue
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / "data"
                part.write_bytes(blob)
                part.replace(dest)


def prepare(root, groups, offline=None):
    sources(root)
    for name, spec in ASSETS.items():
        if spec["category"] not in groups and not ("probe" in groups and name == "plain-s17.pt"):
            continue
        print(f"{name}  {spec['size'] / 1e6:.2f} MB", flush=True)
        if "members" in spec:
            target = (offline if offline else root / "downloads") / name
            if offline:
                if not matches(target, spec):
                    raise ValueError(f"Missing or corrupted offline data archive: {name}")
            else:
                fetch(name, target, spec)
            extract(target, spec, root)
        else:
            fetch(name, root / spec["path"], spec, offline)
    print(f"Ready: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--offline", type=Path, help="Read release files from a local folder")
    parser.add_argument("--all", action="store_true", help="Fetch all checkpoints and data")
    parser.add_argument("--val", action="store_true", help="Also prepare the 50 validation tasks")
    parser.add_argument("--train", action="store_true", help="Also prepare training tensors and videos")
    parser.add_argument("--ablation", action="store_true", help="All seeds, including control models")
    parser.add_argument("--probe", action="store_true", help="Shared linear/MLP probes and seed 17 control")
    args = parser.parse_args()
    groups = {"main"}
    for group in ("val", "train", "ablation", "probe"):
        if args.all or getattr(args, group):
            groups.add(group)
    prepare(args.root, groups, args.offline)


if __name__ == "__main__":
    main()
