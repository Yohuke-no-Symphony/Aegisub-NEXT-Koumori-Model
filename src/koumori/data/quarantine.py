"""Local media exclusions, independent of the immutable source archive and model packages."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .splits import training_sources, verify_training_sources


@dataclass(frozen=True)
class Quarantine:
    path: Path
    sha256: str | None
    items: dict[str, dict]

    @classmethod
    def read(cls, project: Path) -> Quarantine:
        path = project / "data/quarantine.json"
        if path.is_symlink():
            raise ValueError(f"Quarantine must be a local file: {path}")
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return cls(path, None, {})
        data = json.loads(raw)
        if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
                or data["schema_version"] != 1 or not isinstance(data.get("items"), list)):
            raise ValueError(f"Invalid quarantine.json; expected schema_version 1 and items: {path}")
        items = {}
        for item in data["items"]:
            digest = item.get("video_sha256") if isinstance(item, dict) else None
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("quarantine.json requires a complete lowercase video_sha256 per item")
            if digest in items or not isinstance(item.get("reason", ""), str):
                raise ValueError(f"Duplicate video_sha256 or invalid reason in quarantine.json: {digest}")
            items[digest] = item
        return cls(path, hashlib.sha256(raw).hexdigest(), items)

    def check_current(self) -> None:
        if self.read(self.path.parent.parent).sha256 != self.sha256:
            raise ValueError("Quarantine changed during processing; restart with a new version.")

    def check_registered(self, registered: set[str]) -> None:
        unknown = self.items.keys() - registered
        if unknown:
            raise ValueError(f"Unregistered video_sha256 in quarantine.json: {sorted(unknown)}")

    def select(self, sources: dict[Path, dict]) -> tuple[dict[Path, dict], set[Path]]:
        """Filter only after verifying the registered archive, before probing or processing labels."""
        self.check_registered({entry["item"]["video_sha256"] for entry in sources.values()})
        retained = {path: entry for path, entry in sources.items() if entry["item"]["video_sha256"] not in self.items}
        excluded = {entry["media_path"] for path, entry in sources.items() if path not in retained}
        return retained, excluded

    def report(self) -> dict:
        return {"quarantined_count": len(self.items), "quarantined": list(self.items.values())}

    def metadata(self) -> dict:
        return {"input_identity": {"quarantine_sha256": self.sha256}, **self.report()}

    def check_identity(self, metadata: dict) -> None:
        if metadata.get("input_identity", {}).get("quarantine_sha256") != self.sha256:
            raise ValueError("Quarantine changed since preparation; run Prepare with a new version.")

    def check_recordings(self, recordings: list[dict]) -> None:
        if not self.items:
            return
        for recording in recordings:
            digest = recording.get("media_sha256")
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Missing complete media_sha256 for quarantine check; run Prepare with a new version.")
            if digest in self.items:
                raise ValueError(f"Quarantined media in prepared corpus: {digest}. Run Prepare with a new version.")


def managed_project(directory: Path, fallback: Path) -> Path:
    """Resolve the owning project for artifacts/{corpora,prepared}/VERSION without following a version symlink."""
    location = directory.absolute()
    if location.parent.name in ("prepared", "corpora"):
        owner = location.parent.parent
        return owner.parent if owner.name == "artifacts" else owner
    return fallback


def check_prepared(prepared: Path, project: Path | None = None) -> None:
    """Guard training inputs without blocking historical packages or read-only comparisons."""
    root = project or managed_project(prepared, Path.cwd())
    policy = Quarantine.read(root)
    corpus = json.loads((prepared / "corpus.json").read_bytes())
    policy.check_recordings(corpus["recordings"])
    policy.check_identity(corpus)
    verify_training_sources(corpus["recordings"], training_sources(root))
    policy.check_current()
