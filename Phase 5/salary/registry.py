"""Model registry: one folder per trained version, and a pointer to the version that is being served.

registry/<version>/   networks.pt, arrays.npz, encoding.json, meta.json (scores, gate result, date)
registry/current.json the served version; changing it is how a model is promoted or rolled back
"""
import json
import shutil
import time
from pathlib import Path

from .model import Bundle


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def new_version(self):
        day = time.strftime("%Y-%m-%d")
        n = len([p for p in self.root.iterdir() if p.is_dir() and p.name.startswith(day)])
        return f"{day}-{n + 1}"

    def save(self, bundle):
        bundle.save(self.root / bundle.meta["version"])

    def update_meta(self, version, **changes):
        path = self.root / version / "meta.json"
        meta = json.load(open(path))
        meta.update(changes)
        json.dump(meta, open(path, "w"), indent=1)
        return meta

    def load(self, version):
        return Bundle.load(self.root / version)

    def current_version(self):
        p = self.root / "current.json"
        return json.load(open(p))["version"] if p.exists() else None

    def promote(self, version):
        old = self.current_version()
        if old and old != version and (self.root / old / "meta.json").exists():
            self.update_meta(old, status="retired")
        self.update_meta(version, status="serving")
        json.dump({"version": version, "since": time.strftime("%Y-%m-%d %H:%M:%S")}, open(self.root / "current.json", "w"))

    def versions(self):
        metas = [json.load(open(p / "meta.json")) for p in self.root.iterdir() if p.is_dir() and (p / "meta.json").exists()]
        return sorted(metas, key=lambda m: m["created"])

    def drop_weights(self, version):
        """A rejected candidate keeps its record (meta.json) but not its networks."""
        for name in ["networks.pt", "arrays.npz"]:
            (self.root / version / name).unlink(missing_ok=True)

    def reset(self):
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
