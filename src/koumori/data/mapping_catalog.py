"""Discover project-local ASS profiles and conservatively resolve one for a single source."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .curated import _registration_evidence
from .mapping import inspect_document, load_profile, resolve_rule, specificity

_PROFILE_DIRS = (("data/mappings", "local"), ("configs/mappings", "project"))
_TEMPORARY = {"tmp", "temp", "bak", "partial", "part", "swp", "backup"}


def _permitted(path: Path, root: Path) -> bool:
    try:
        return path.is_relative_to(root) and not path.is_symlink() and path.resolve() == path
    except (OSError, RuntimeError):
        return False


def _normal_name(name: str) -> bool:
    return (not name.startswith((".", "~", "#")) and not name.endswith(("~", "#"))
            and _TEMPORARY.isdisjoint(name.lower().split(".")))


def _catalog_files(root: Path, warnings: list[str]):
    def failed(error: OSError) -> None:
        warnings.append(f"无法读取映射目录 {error.filename}")

    for relative, source in _PROFILE_DIRS:
        directory = root / relative
        if not _permitted(directory, root) or not directory.is_dir():
            continue
        for parent, directories, filenames in directory.walk(on_error=failed, follow_symlinks=False):
            directories[:] = sorted(name for name in directories
                                    if _normal_name(name) and _permitted(parent / name, directory))
            for name in sorted(filenames):
                path = parent / name
                if (path.suffix.lower() == ".json" and _normal_name(name)
                        and _permitted(path, directory) and path.is_file()):
                    yield path, source


def _snapshot_manifest(root: Path) -> dict:
    config = root / "configs/corpus.json"
    if not _permitted(config, root):
        raise ValueError("工程配置路径无效")
    settings = json.loads(config.read_text(encoding="utf-8-sig")) if config.is_file() else {}
    manifest = (config.parent / settings.get("source_manifest", "../data/source-manifest.json")).absolute()
    manifest = Path(manifest.parent.resolve()) / manifest.name
    if not _permitted(manifest, root):
        raise ValueError("样本清单必须位于工程内")
    if not manifest.exists():
        return {"items": []}
    archive = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if (archive.get("schema_version") != 2 or archive.get("status") != "complete"
            or not isinstance(archive.get("items"), list)):
        raise ValueError("样本清单无效")
    return archive


def _snapshots(root: Path, document: dict, manifest: dict):
    digest = document["sha256"]
    for item in manifest["items"]:
        if digest not in (item.get("ass_sha256"), item.get("source_ass_sha256")):
            continue
        entry = {"item": item}
        _registration_evidence(entry, root)
        if "mapping_profile" not in entry:
            continue
        if digest not in (item["ass_sha256"], entry["registration"]["original_ass_sha256"]):
            raise ValueError("登记的原始 ASS 校验未通过")
        path = root / item["mapping_profile_path"]
        if not _permitted(path, root):
            raise ValueError("映射快照路径无效")
        yield path, entry["mapping_profile"]


@dataclass
class _Candidate:
    path: Path
    source: str
    profile: dict
    matched: int = 0
    concrete: int = 0
    specificity: int = 0
    combinations: int = 0
    pending: bool = False
    conflict: bool = False
    primary: bool = False

    def evaluate(self, rows: list[dict]) -> None:
        for row in rows:
            status, rule = resolve_rule((row["style"], row["actor"], row["effect"]), self.profile)
            self.conflict |= status == "conflict"
            self.pending |= status == "pending" and rule["style"] != "*"
            if status != "mapped":
                continue
            self.matched += row["count"]
            if rule["style"] != "*":
                self.concrete += row["count"]
                self.specificity += row["count"] * specificity(rule)
                self.combinations += 1
                self.primary |= rule["usage"] == "primary"

    @property
    def score(self) -> tuple[int, int, int]:
        return self.concrete, self.specificity, self.combinations


def _choose(candidates: list[_Candidate], total: int, warnings: list[str]) -> tuple[str, _Candidate | None]:
    snapshots = [item for item in candidates if item.source == "snapshot"]
    if snapshots:
        if len(snapshots) == 1:
            return "snapshot", snapshots[0]
        warnings.append("该 ASS 对应多个登记快照，请明确选择映射模板。")
        return "ambiguous", None
    eligible = []
    for item in candidates:
        if item.conflict:
            warnings.append(f"模板「{item.profile['name']}」有同等优先级的冲突规则，无法自动选择。")
        elif item.primary and 2 * item.concrete > total:
            eligible.append(item)
    if not eligible:
        if any(item.conflict or item.concrete or item.pending for item in candidates):
            warnings.append("无法确认唯一适用的主字幕模板，请手动选择。")
            return "ambiguous", None
        if any(item.matched for item in candidates):
            warnings.append("仅命中通配规则，未自动应用模板。")
        return "none", None
    eligible.sort(key=lambda item: item.score, reverse=True)
    if len(eligible) > 1 and eligible[0].score == eligible[1].score:
        warnings.append("多个模板具有相同的覆盖率和规则具体性，请手动选择。")
        return "ambiguous", None
    return "auto", eligible[0]


def select_profile(root: Path | None, document: dict | None, manual: str | None = None, *,
                   manifest: dict | None = None) -> tuple[dict, dict | None]:
    """Return one JSON preview plus the exact in-memory profile to freeze on registration."""
    warnings, candidates = [], {}
    rows = inspect_document(document) if document else []
    total = sum(row["count"] for row in rows)
    damaged = False
    if root is not None:
        if not root.is_dir():
            raise ValueError("找不到工程目录")
        for path, source in _catalog_files(root, warnings):
            try:
                candidates[path] = _Candidate(path, source, load_profile(path))
            except (OSError, ValueError) as error:
                warnings.append(f"已跳过无效模板 {path.relative_to(root)}，{error}")
        if document:
            try:
                for path, profile in _snapshots(root, document, manifest or _snapshot_manifest(root)):
                    candidates[path] = _Candidate(path, "snapshot", profile)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                damaged = True
                warnings.append(f"无法验证该 ASS 的登记快照，请检查清单和归档。{error}")
    selected, selected_path, selection = None, None, "none"
    if manual is not None:
        selection = "manual"
        if manual.lstrip().startswith("{"):
            selected = load_profile(manual)
        else:
            selected_path = ((root or Path.cwd()) / manual.removeprefix("@")).resolve()
            if selected_path not in candidates:
                candidates[selected_path] = _Candidate(selected_path, "manual", load_profile(selected_path))
            selected = candidates[selected_path].profile
    for candidate in candidates.values():
        candidate.evaluate(rows)
    if document and selected is None:
        if damaged:
            selection = "ambiguous"
        else:
            selection, choice = _choose(list(candidates.values()), total, warnings)
            if choice:
                selected, selected_path = choice.profile, choice.path
    if selected:
        for row in rows:
            row["status"], rule = resolve_rule((row["style"], row["actor"], row["effect"]), selected)
            if rule:
                row["suggestion"] = rule
    profiles = [{"name": item.profile["name"], "path": str(item.path), "source": item.source,
                 "matched": item.matched, "total": total} for item in candidates.values()]
    return {"rows": rows, "profiles": profiles, "selection": selection,
            "selected_path": str(selected_path) if selected_path is not None else None, "warnings": warnings}, selected
