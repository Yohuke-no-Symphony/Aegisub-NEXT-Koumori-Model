"""Read-only ASS inspection and deterministic label mapping shared by registration and preparation."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from .ass import authored_events, domain_for_style, language, read_ass, role_key
from .merge_ass import unknown_ranges
from .splits import merge_ranges

_KEYS = ("style", "actor", "effect")
_LABELS = ("role", "domain", "language", "usage", "group")


def load_profile(value: str | Path | dict) -> dict:
    """Load a versioned mapping from a JSON file or literal, rejecting ambiguous rule fields."""
    if isinstance(value, Path):
        value = json.loads(value.read_text(encoding="utf-8-sig"))
    elif isinstance(value, str):
        value = json.loads(value if value.lstrip().startswith("{")
                           else Path(value.removeprefix("@")).read_text(encoding="utf-8-sig"))
    if (not isinstance(value, dict) or set(value) != {"schema_version", "name", "rules"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or not isinstance(value["name"], str) or not value["name"].strip() or not isinstance(value["rules"], list)):
        raise ValueError("A mapping profile requires schema_version 1, a name and a rules array")
    rules = []
    for index, row in enumerate(value["rules"], 1):
        if (not isinstance(row, dict) or set(row) - set(_KEYS + _LABELS)
                or not isinstance(row.get("style"), str) or not row["style"].strip()
                or any(row.get(key) is not None and not isinstance(row[key], str) for key in ("actor", "effect"))
                or not all(isinstance(row.get(key), str) for key in ("role", "language"))
                or row.get("domain") not in ("speech", "singing", "unknown")
                or row.get("usage") not in ("primary", "translation", "ignore", "pending")
                or not isinstance(row.get("group"), bool)):
            raise ValueError(f"Invalid ASS mapping rule #{index}")
        rules.append({key: row.get(key) for key in _KEYS + _LABELS})
    return {"schema_version": 1, "name": value["name"], "rules": rules}


def _key(source: dict) -> tuple[str, str, str]:
    return source["style"], source["actor"], source["effect"]


def specificity(rule: dict) -> int:
    return sum((rule["style"] != "*", rule.get("actor") is not None, rule.get("effect") is not None))


def resolve_rule(key: tuple[str, str, str], profile: dict | None) -> tuple[str, dict | None]:
    style, actor, effect = key
    best, labels = -1, {}
    for rule in profile["rules"] if profile else ():
        if (rule["style"] not in (style, "*") or rule.get("actor") not in (None, actor)
                or rule.get("effect") not in (None, effect)):
            continue
        score = specificity(rule)
        if score > best:
            best, labels = score, {}
        if score == best:
            labels[tuple(rule[field] for field in _LABELS)] = rule
    if not labels:
        return "unmapped", None
    if len(labels) > 1:
        return "conflict", None
    rule = next(iter(labels.values()))
    return ("pending" if rule["usage"] == "pending" else "mapped"), rule


def inspect_ass(path: Path, profile: dict | None = None) -> dict:
    """Count exactly the authored combinations eligible for mapping, without modifying an archive."""
    return {"rows": inspect_document(read_ass(path), profile)}


def inspect_document(document: dict, profile: dict | None = None) -> list[dict]:
    events, _ = authored_events(document, mapped=True)
    rows = {}
    for event in events:
        source = event["source"]
        key = _key(source)
        if key not in rows:
            status, rule = resolve_rule(key, profile)
            selectors = dict(zip(_KEYS, key))
            style = source["style"]
            suggestion = rule or {**selectors, "role": source["actor"] or role_key(style),
                                  "domain": domain_for_style(style), "language": language(style) or "",
                                  "usage": "primary", "group": "合唱" in style}
            rows[key] = {**selectors, "status": status, "count": 0, "example": source["text"],
                         "suggestion": suggestion}
        rows[key]["count"] += 1
    return list(rows.values())


def _excluded(event: dict, reason: str) -> dict:
    return {"line": event["source"]["line"], "start": event["start"], "end": event["end"],
            "source": event["source"], "reason": "mapping_" + reason,
            "status": "excluded" if reason == "ignore" else "review_required"}


def voice_key(event: dict) -> tuple[str, str] | None:
    """Keep distinct ASS actors apart when a template intentionally leaves the role label blank."""
    if "role" not in event:
        return None
    return ("role", event["role"]) if event["role"] else ("actor", event["source"]["actor"])


def recover_mapped(document: dict, profile: dict, tolerance: float = .1) -> tuple[list[dict], list[dict]]:
    """Map primary events, associate translations, and keep unresolved intervals out of supervision."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid bilingual tolerance")
    events, exclusions = authored_events(document, mapped=True)
    primaries, translations, decisions = {}, [], {}
    for event in events:
        source = event["source"]
        key = _key(source)
        if key not in decisions:
            decisions[key] = resolve_rule(key, profile)
        status, rule = decisions[key]
        if status != "mapped":
            exclusions.append(_excluded(event, status))
            continue
        labels = {field: rule[field] for field in _LABELS}
        source.update(labels)
        event.update(labels)
        if rule["usage"] == "ignore":
            exclusions.append(_excluded(event, "ignore"))
        elif rule["usage"] == "translation":
            translations.append(event)
        else:
            span = event["start"], event["end"], voice_key(event)
            if span in primaries:
                primaries[span]["aliases"].append({**source, "association": "same_role_identical_span"})
            else:
                primaries[span] = event
    output = sorted(primaries.values(), key=lambda event: (event["start"], event["end"]))
    by_role = defaultdict(list)
    for event in output:
        by_role[voice_key(event)].append(event)
    starts = {role: [row["start"] for row in rows] for role, rows in by_role.items()}
    for translation in translations:
        role = voice_key(translation)
        times = starts.get(role, [])
        left = bisect_left(times, translation["start"] - tolerance - 1e-9)
        right = bisect_right(times, translation["start"] + tolerance + 1e-9)
        matches = [(abs(event["start"] - translation["start"]) + abs(event["end"] - translation["end"]), event)
                   for event in by_role[role][left:right] if abs(event["end"] - translation["end"]) <= tolerance + 1e-9]
        matches.sort(key=lambda hit: hit[0])
        if not matches or (len(matches) > 1 and math.isclose(matches[0][0], matches[1][0], abs_tol=1e-9)):
            exclusions.append(_excluded(translation, "unresolved_translation"))
        else:
            matches[0][1]["aliases"].append({**translation["source"], "association": "mapped_translation"})
    return output, exclusions


def supervised_ranges(declared: list[dict], duration: float, events: list[dict], exclusions: list[dict]) -> list[dict]:
    """Mask unresolved and partially covered voices, including any overlapping incomplete targets."""
    pending = [row for row in exclusions if row.get("status") == "review_required"]
    blocked = pending + unknown_ranges(declared, duration)
    # A primary crossing a masked region cannot be treated as silence on either side of the gap.
    regions = []
    for row, masked in sorted([(row, True) for row in blocked] + [(row, False) for row in events],
                              key=lambda pair: pair[0]["start"]):
        if regions and row["start"] < regions[-1]["end"]:
            regions[-1]["end"] = max(regions[-1]["end"], row["end"])
            regions[-1]["masked"] |= masked
        else:
            regions.append({"start": row["start"], "end": row["end"], "masked": masked})
    if not any(not row["masked"] for row in regions):
        return []
    return unknown_ranges(merge_ranges([row for row in regions if row["masked"]]), duration)


def event_counts(events: list[dict], exclusions: list[dict]) -> dict:
    """Count supervised turns participating in any real overlap and unresolved source lines separately."""
    ordered = sorted(events, key=lambda row: row["start"])
    overlaps, latest_end = 0, 0.
    for index, row in enumerate(ordered):
        if latest_end > row["start"] or (index + 1 < len(ordered) and ordered[index + 1]["start"] < row["end"]):
            overlaps += 1
        latest_end = max(latest_end, row["end"])
    domains = Counter(event["domain"] for event in events)
    return {"pending_events": sum(row.get("status") == "review_required" for row in exclusions),
            "overlap_events": overlaps, "singing_events": domains["singing"], "speech_events": domains["speech"]}


def main(argv: list[str] | None = None) -> None:
    from .mapping_catalog import select_profile

    parser = argparse.ArgumentParser(description="Inspect an ASS file and preview exact mapping decisions")
    parser.add_argument("--root", type=Path, help="Look up project-local profiles and verified registration snapshots")
    parser.add_argument("--ass", type=Path)
    parser.add_argument("--profile", help="Path to a mapping profile or literal JSON")
    args = parser.parse_args(argv)
    if not args.root and not args.ass:
        parser.error("--root or --ass is required")
    try:
        root = args.root.resolve() if args.root else None
        document = read_ass(((root or Path.cwd()) / args.ass).resolve()) if args.ass else None
        result, selected = select_profile(root, document, args.profile)
        if selected and document and any(rule["usage"] == "translation" for rule in selected["rules"]):
            config = root / "configs/corpus.json" if root else None
            settings = json.loads(config.read_text(encoding="utf-8-sig")) if config and config.is_file() else {}
            _, excluded = recover_mapped(document, selected, settings.get("bilingual_tolerance_seconds", .1))
            unresolved = Counter(_key(row["source"]) for row in excluded
                                 if row.get("reason") == "mapping_unresolved_translation")
            for row in result["rows"]:
                if count := unresolved[_key(row)]:
                    row["unpaired_translations"] = count
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"ASS mapping failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
