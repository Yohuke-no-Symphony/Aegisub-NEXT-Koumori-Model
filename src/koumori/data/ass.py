"""Read ASS source events without executing rendering templates."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def timestamp_seconds(value: str) -> float:
    hours, minutes, seconds = value.strip().split(":")
    return round(int(hours) * 3600 + int(minutes) * 60 + float(seconds), 3)


def read_ass(path: Path) -> dict:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    section = ""
    fields: list[str] = []
    metadata: dict[str, str] = {}
    events: list[dict] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if line.startswith("["):
            section = line.strip().lower()
            continue
        if section in ("[script info]", "[aegisub project garbage]") and ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip()
        if section != "[events]":
            continue
        if line.startswith("Format:"):
            fields = [field.strip().lower() for field in line.split(":", 1)[1].split(",")]
            continue
        if not line.startswith(("Dialogue:", "Comment:")):
            continue
        if not fields or "text" not in fields or fields[-1] != "text":
            raise ValueError(f"Unsupported ASS event format at {path}:{line_number}")
        kind, body = line.split(":", 1)
        values = body.lstrip().split(",", len(fields) - 1)
        if len(values) != len(fields):
            raise ValueError(f"Malformed ASS event at {path}:{line_number}")
        event = dict(zip(fields, values))
        event.update(
            kind=kind,
            line=line_number,
            start=timestamp_seconds(event["start"]),
            end=timestamp_seconds(event["end"]),
            text_plain=re.sub(r"\{[^}]*\}", "", event["text"]).replace(r"\N", " ").replace(r"\n", " ").strip(),
        )
        events.append(event)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "metadata": metadata, "events": events}


def language(style: str) -> str | None:
    if "日语" in style or re.search(r"\bjp(?:左|右)?\b", style, re.IGNORECASE):
        return "ja"
    if "中文" in style or re.search(r"\bsc(?:左|右)?\b", style, re.IGNORECASE):
        return "zh"
    return None


def role_key(style: str) -> str:
    return re.sub(r"\s|-|中文|日语|歌词|合唱|暂定|LIVE|sc|jp|左|右|黑白", "", style, flags=re.IGNORECASE)


def domain_for_style(style: str) -> str:
    return "singing" if re.search(r"歌词|合唱|歌$", style) else "speech"


def authored_events(document: dict, *, mapped: bool = False) -> tuple[list[dict], list[dict]]:
    """Recover source records before any role, translation or coincident-span decisions."""
    events = document["events"]
    originals = [event for event in events if event["kind"] == "Comment" and event.get("effect", "").strip() == "karaoke"]
    original_styles = {event.get("style", "") for event in originals}
    manual_originals: list[dict] = []
    manual_children: set[int] = set()
    for original in events:
        if original["kind"] != "Comment" or original.get("effect", "") or not original["text_plain"]:
            continue
        children = [event for event in events if event["kind"] == "Dialogue"
                    and event.get("style") == original.get("style")
                    and (not mapped or event.get("name", event.get("actor")) == original.get("name", original.get("actor")))
                    and original["start"] <= event["start"] < original["end"]
                    and event["end"] <= original["end"] + 0.5
                    and len(event["text_plain"]) <= 2 and event["text_plain"]
                    and event["text_plain"] in original["text_plain"]
                    and re.search(r"\\(?:move|t|pos)\(", event["text"])]
        if len(children) >= 3 and all(len(event["text_plain"]) < len(original["text_plain"]) for event in children):
            manual_originals.append(original)
            manual_children.update(event["line"] for event in children)
    manual_lines = {event["line"] for event in manual_originals}
    # Frame-by-frame positional animation retains one authored text over contiguous frames.
    frame_originals: dict[int, list[dict]] = {}
    frame_children: set[int] = set()
    run: list[dict] = []
    def finish_run() -> None:
        if len(run) >= 3:
            frame_originals[run[0]["line"]] = list(run)
            frame_children.update(event["line"] for event in run[1:])
        run.clear()
    for event in events:
        fragment = (event["kind"] == "Dialogue" and 0 < event["end"] - event["start"] <= 0.061
                    and event["text_plain"] and re.search(r"\\pos\(", event["text"])
                    and not event.get("effect", "") and event["line"] not in manual_children)
        continues = (run and fragment and event.get("style") == run[-1].get("style")
                     and (not mapped or event.get("name", event.get("actor")) == run[-1].get("name", run[-1].get("actor")))
                     and event["text_plain"] == run[-1]["text_plain"]
                     and abs(event["start"] - run[-1]["end"]) < 0.011)
        if run and not continues:
            finish_run()
        if fragment:
            run.append(event)
    finish_run()
    recovered: list[dict] = []
    exclusions: list[dict] = []
    for event in events:
        style = event.get("style", "")
        effect = event.get("effect", "").strip()
        reason = None
        if event["end"] <= event["start"]:
            reason = "nonpositive_interval"
        elif not event["text_plain"]:
            reason = "empty_text"
        elif re.search(r"\\p[1-9]", event["text"]):
            reason = "drawing"
        elif not mapped and re.search(r"staff|注释|标题|片名|字幕组|广告", style, re.IGNORECASE):
            reason = "nonvocal_annotation_style"
        elif event["kind"] == "Comment" and effect != "karaoke" and event["line"] not in manual_lines:
            reason = "template_or_editor_comment"
        elif event["line"] in manual_children:
            reason = "manual_render_child"
        elif event["line"] in frame_children:
            reason = "frame_render_child"
        elif event["kind"] == "Dialogue" and effect == "fx" and style in original_styles:
            reason = "generated_render_child"
        elif event["kind"] == "Dialogue" and effect == "fx":
            reason = "render_child_without_source"
        if reason:
            exclusions.append({"line": event["line"], "reason": reason, "start": event["start"], "end": event["end"]})
            continue
        frame_run = frame_originals.get(event["line"])
        provenance_kind = "frame_animation_original" if frame_run else "manual_effect_original" if event["line"] in manual_lines else "karaoke_original" if effect == "karaoke" and event["kind"] == "Comment" else "dialogue"
        end = frame_run[-1]["end"] if frame_run else event["end"]
        recovered.append({
            "start": event["start"], "end": end, "domain": domain_for_style(style),
            "source": {"ass_path": document["path"], "ass_sha256": document["sha256"], "line": event["line"], "style": style,
                       "actor": event.get("name", event.get("actor", "")),
                       "effect": event.get("effect", "") if mapped else effect, "kind": provenance_kind,
                       "raw_start": event["start"], "raw_end": end, "text": event["text_plain"],
                       **({"frame_lines": [frame["line"] for frame in frame_run]} if frame_run else {})},
            "aliases": [],
        })
    return recovered, exclusions


def recover_events(document: dict, bilingual_tolerance: float = 0.1) -> tuple[list[dict], list[dict]]:
    """Recover authored lines and retain editorial spacing and real overlaps."""
    recovered, exclusions = authored_events(document)
    # A bilingual twin is a source association, never an averaging of its boundaries.
    output: list[dict] = []
    for candidate in recovered:
        source = candidate["source"]
        twin = next((prior for prior in reversed(output[-8:])
                     if abs(prior["source"]["line"] - source["line"]) <= 2
                     and language(source["style"]) and language(prior["source"]["style"])
                     and language(source["style"]) != language(prior["source"]["style"])
                     and role_key(source["style"]) == role_key(prior["source"]["style"])
                     and abs(candidate["start"] - prior["start"]) <= bilingual_tolerance + 1e-9
                     and abs(candidate["end"] - prior["end"]) <= bilingual_tolerance + 1e-9), None)
        if twin is not None:
            twin["aliases"].append({**source, "association": "adjacent_bilingual_twin"})
        else:
            output.append(candidate)
    # The model detects all voices without identities: equal spans are one target with all sources retained.
    spans: dict[tuple[float, float], dict] = {}
    for candidate in output:
        key = (candidate["start"], candidate["end"])
        if key in spans:
            spans[key]["aliases"].append({**candidate["source"], "association": "identical_span"})
            spans[key]["aliases"].extend(candidate["aliases"])
        else:
            spans[key] = candidate
    return sorted(spans.values(), key=lambda item: (item["start"], item["end"])), exclusions
