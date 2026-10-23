"""Evidence-based ASS/media pairing and authored-version selection."""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


def normalized_title(value: str) -> str:
    value = Path(value.replace("\\", "/")).stem
    value = re.sub(r"[【\[][^】\]]*[】\]]", "", value)
    value = re.split(r"[@＠]", value)[0]
    value = re.sub(r"(?:clisleonard|clisleoanrd|某文酱|云雀之秋|哀羽|森のイカ|琰月|小代|小满|名菜[^\s]*|早乙女aku|田中|圈|橘)(?:\s*[vV]?\d+)?$", "", value.strip(), flags=re.IGNORECASE)
    return "".join(character.lower() for character in unicodedata.normalize("NFKC", value) if character.isalnum())


def version_key(path: Path) -> tuple:
    matches = re.findall(r"[vV](\d+)|([0-9]+)稿", path.stem)
    version = max((int(left or right) for left, right in matches), default=0)
    return version, path.name


def select_gold_documents(paths: list[Path], root: Path) -> tuple[list[Path], list[dict]]:
    """Use explicitly checked sources, including checked parts stored in backups."""
    candidates = [path for path in paths if "【已校】" in path.name and not any(token in path.name for token in ("待校", "待二校", "空轴"))]
    groups: dict[tuple, list[Path]] = defaultdict(list)
    for path in candidates:
        groups[tuple(path.relative_to(root).parts[:2])].append(path)
    selected: list[Path] = []
    superseded: list[dict] = []
    for _, members in sorted(groups.items()):
        direct = [path for path in members if len(path.relative_to(root).parts) == 3]
        if not direct:
            selected.extend(members)
            continue
        titles: dict[str, list[Path]] = defaultdict(list)
        for path in direct:
            key = re.sub(r"v\d+|\d+稿", "", normalized_title(path.name), flags=re.IGNORECASE)
            titles[key].append(path)
        retained = [max(versions, key=version_key) for versions in titles.values()]
        selected.extend(retained)
        for path in members:
            if path not in retained:
                superseded.append({"path": str(path), "reason": "checked_project_final_supersedes_part_or_version", "selected": [str(item) for item in retained]})
    return sorted(selected), superseded


def pair_document(document: dict, media: list[dict], source_root: Path, overrides: dict[str, str]) -> tuple[dict | None, dict]:
    path = Path(document["path"])
    relative = path.relative_to(source_root).as_posix()
    project = "/".join(path.relative_to(source_root).parts[:2])
    candidates = [item for item in media if item["project"] == project]
    evidence: dict = {"ass_path": relative, "project": project}
    if relative in overrides:
        chosen = next((item for item in media if item["relative_path"] == overrides[relative]), None)
        if chosen is None:
            raise ValueError(f"Pair override media is missing: {overrides[relative]}")
        return chosen, {**evidence, "method": "explicit_verified_override", "media_path": chosen["relative_path"]}
    references = [document["metadata"].get(key, "").replace("\\", "/") for key in ("Audio File", "Video File")]
    references = [reference for reference in references if reference and not reference.startswith("?")]
    for reference in references:
        exact = str((path.parent / reference).resolve())
        matches = [item for item in candidates if item["media_path"] == exact]
        if not matches:
            basename = reference.rsplit("/", 1)[-1]
            matches = [item for item in candidates if Path(item["media_path"]).name == basename]
        if len(matches) == 1:
            return matches[0], {**evidence, "method": "ass_media_reference", "reference": reference, "media_path": matches[0]["relative_path"]}
    if not candidates:
        return None, {**evidence, "status": "unresolved", "reason": "no_media_in_project"}
    reference_titles = [normalized_title(reference) for reference in references] or [normalized_title(path.name)]
    ranked: list[tuple[float, dict]] = []
    for candidate in candidates:
        title = normalized_title(candidate["relative_path"])
        score = max(difflib.SequenceMatcher(None, title, reference).ratio() for reference in reference_titles)
        if any(token in Path(candidate["relative_path"]).name for token in ("【熟】", "【熟肉】", "【终稿】", "_Release", "_x264")):
            score -= 0.08
        ranked.append((score, candidate))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["relative_path"]))
    best_score, best = ranked[0]
    gap = best_score - ranked[1][0] if len(ranked) > 1 else 1.0
    evidence.update(reference_titles=reference_titles, candidates=[{"path": item["relative_path"], "score": round(score, 4)} for score, item in ranked])
    if len(candidates) == 1 or (best_score >= 0.8 and gap >= 0.045):
        return best, {**evidence, "method": "single_project_media" if len(candidates) == 1 else "normalized_reference_unique", "media_path": best["relative_path"]}
    return None, {**evidence, "status": "unresolved", "reason": "ambiguous_media_versions"}


def declared_range(path: Path, duration: float) -> tuple[float, float] | None:
    for start, end in re.findall(r"[【\[]([0-9_]+)-([0-9_]+|END|End|end|结尾)[】\]]", path.name):
        def convert(value: str) -> float:
            if "_" in value:
                parts = [int(part) for part in value.split("_")]
                if len(parts) == 3:
                    return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
            number = int(value)
            return float((number // 100 * 60 + number % 100) * 60 if number >= 100 else number * 60)
        return convert(start), duration if end.lower() in ("end", "结尾") else min(convert(end), duration)
    return None
