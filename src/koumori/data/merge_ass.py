"""Merge checked ASS parts without retiming or regenerating authored events."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

_SECTIONS = {"[script info]", "[aegisub project garbage]", "[v4+ styles]", "[events]"}
_EDITORIAL_KEYS = {"title", "original script", "original translation", "original editing", "original timing",
                   "synch point", "script updated by", "update details"}


def _record(line: str, count: int) -> tuple[str, list[str], str]:
    content = line.rstrip("\r\n")
    newline = line[len(content):]
    key, body = content.split(":", 1)
    value = body.lstrip(" \t")
    prefix = key + ":" + body[:len(body) - len(value)]
    fields = value.split(",", count - 1)
    if len(fields) != count:
        raise ValueError(f"Invalid ASS record: {content}")
    return prefix, fields, newline


def _format(block: dict) -> tuple[str, ...]:
    formats = [tuple(value.strip().lower() for value in line.split(":", 1)[1].strip().split(","))
               for _, line in block["rows"] if line.startswith("Format:")]
    if len(formats) != 1 or len(set(formats[0])) != len(formats[0]):
        raise ValueError("Each ASS section needs one unambiguous Format line")
    return formats[0]


def _metadata(block: dict) -> dict[str, str]:
    return {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
            for _, line in block["rows"] if ":" in line and not line.lstrip().startswith(";")}


def _read_source(path: Path) -> dict:
    raw = path.read_bytes()
    preamble, blocks = [], []
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(keepends=True), 1):
        if line.strip().startswith("["):
            name = line.strip().lower()
            if name not in _SECTIONS:
                raise ValueError(f"Unsupported section {line.strip()} in {path}")
            if any(block["name"] == name for block in blocks):
                raise ValueError(f"Repeated section {name} in {path}")
            blocks.append({"name": name, "header": line, "rows": []})
        elif blocks:
            blocks[-1]["rows"].append((number, line))
        else:
            preamble.append(line)
    sections = {block["name"]: block for block in blocks}
    if set(sections) != _SECTIONS:
        raise ValueError(f"Missing required ASS sections in {path}")
    style_format = _format(sections["[v4+ styles]"])
    event_format = _format(sections["[events]"])
    if "name" not in style_format or not {"style", "start", "end", "text", "effect"} <= set(event_format):
        raise ValueError(f"Unsupported ASS field layout in {path}")
    if event_format[-1] != "text":
        raise ValueError("ASS Text must be the final event field")
    styles = {}
    for _, line in sections["[v4+ styles]"]["rows"]:
        if not line.startswith("Style:"):
            if line.strip() and not line.startswith("Format:") and not line.lstrip().startswith(";"):
                raise ValueError(f"Unsupported style-section content in {path}")
            continue
        prefix, values, newline = _record(line, len(style_format))
        name = values[style_format.index("name")].strip()
        if not name or name in styles:
            raise ValueError(f"Duplicate or empty style name in {path}: {name}")
        styles[name] = {"prefix": prefix, "values": values, "newline": newline, "line": line}
    events, undefined_comments = [], set()
    for number, line in sections["[events]"]["rows"]:
        if not line.startswith(("Dialogue:", "Comment:")):
            if line.strip() and not line.startswith("Format:") and not line.lstrip().startswith(";"):
                raise ValueError(f"Unsupported event-section content in {path}:{number}")
            continue
        prefix, values, newline = _record(line, len(event_format))
        style = values[event_format.index("style")].strip()
        if style not in styles:
            if line.startswith("Dialogue:"):
                raise ValueError(f"Undefined dialogue style {style} in {path}:{number}")
            undefined_comments.add(style)
        effect = values[event_format.index("effect")].strip().lower()
        if effect.startswith(("template", "code")):
            raise ValueError(f"Executable ASS templates need separate review: {path}:{number}")
        events.append({"source_line": number, "prefix": prefix, "values": values, "newline": newline})
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "preamble": preamble,
            "blocks": blocks, "sections": sections, "style_format": style_format, "event_format": event_format,
            "styles": styles, "events": events, "undefined_comment_styles": sorted(undefined_comments),
            "script_info": _metadata(sections["[script info]"]),
            "project_info": _metadata(sections["[aegisub project garbage]"]),
            "bom": raw.startswith(b"\xef\xbb\xbf"), "newline": "\r\n" if b"\r\n" in raw else "\n"}


def _reset_styles(text: str, mapping: dict[str, str]) -> str:
    def replace_block(block: re.Match) -> str:
        return re.sub(r"\\r([^\\}]+)", lambda match: "\\r" + mapping.get(match[1], match[1]), block[0])
    return re.sub(r"\{[^}]*\}", replace_block, text)


def merge_ass_parts(source_paths: list[Path], *, header_source: Path, source_video_name: str,
                    output_video_name: str, use_header_values_for: tuple[str, ...] = ()) -> tuple[bytes, dict]:
    """Preserve ordered source events, namespace conflicting styles, and return bytes plus provenance.

    Callers order parts by declared media range and resolve revisions before merging. Only explicit
    YCbCr Matrix differences may use the chosen header; other rendering conflicts are rejected.
    References must share the expected video basename; callers verify media identity with their
    source manifest and hashes. This function never writes source files.
    """
    paths = [Path(path).resolve() for path in source_paths]
    if len(paths) < 2 or len(set(paths)) != len(paths) or header_source.resolve() not in paths:
        raise ValueError("A merge needs distinct source parts and one of them as its header")
    if set(use_header_values_for) - {"YCbCr Matrix"}:
        raise ValueError("Only YCbCr Matrix may use an explicit header-value policy")
    for name in (source_video_name, output_video_name):
        if not name or name in {".", ".."} or any(character in name for character in ("/", "\\", "\r", "\n")):
            raise ValueError("Video references must be local basenames")
    sources = [_read_source(path) for path in paths]
    anchor = sources[paths.index(header_source.resolve())]
    for source in sources:
        if source["style_format"] != anchor["style_format"] or source["event_format"] != anchor["event_format"]:
            raise ValueError("ASS field layouts differ between source parts")
        for key in ("Audio File", "Video File"):
            reference = source["project_info"].get(key, source["script_info"].get(key, ""))
            if reference.replace("\\", "/").rsplit("/", 1)[-1] != source_video_name:
                raise ValueError(f"ASS references a different video: {source['path']} ({key}={reference})")
    conflicts = []
    for key in sorted({key for source in sources for key in source["script_info"]}):
        if key.lower() in _EDITORIAL_KEYS or key in {"Audio File", "Video File"}:
            continue
        values = [source["script_info"].get(key) for source in sources]
        if len(set(values)) > 1:
            if key not in use_header_values_for or key not in anchor["script_info"]:
                raise ValueError(f"Conflicting Script Info setting {key}: {values}")
            conflicts.append({"key": key, "source_values": values, "selected_value": anchor["script_info"][key],
                              "policy": "explicit_header_value", "header_source": anchor["path"]})

    name_index = anchor["style_format"].index("name")
    reserved_names = {name for source in sources for name in source["styles"]}
    definitions, style_lines, report_sources = {}, [], []
    for index, source in enumerate(sources, 1):
        mapping = {}
        for name, style in source["styles"].items():
            identity = (name, tuple(value.strip() for pos, value in enumerate(style["values"]) if pos != name_index))
            if identity in definitions:
                mapping[name] = definitions[identity]
                continue
            assigned = name
            if any(previous[0] == name for previous in definitions):
                suffix = 1
                assigned = f"{name}__part{index:02d}"
                while assigned in reserved_names:
                    assigned = f"{name}__part{index:02d}_{suffix}"
                    suffix += 1
                reserved_names.add(assigned)
            mapping[name] = assigned
            definitions[identity] = assigned
            values = list(style["values"])
            values[name_index] = assigned
            line = style["line"] if assigned == name else style["prefix"] + ",".join(values) + style["newline"]
            style_lines.append(line)
        source["style_mapping"] = mapping
        report_sources.append({"path": source["path"], "sha256": source["sha256"],
                               "script_info": source["script_info"], "project_info": source["project_info"],
                               "event_count": len(source["events"]), "style_mapping": mapping,
                               "undefined_comment_styles": source["undefined_comment_styles"]})

    output, provenance = [], []
    newline = anchor["newline"]
    def append(line: str) -> None:
        output.append(line if line.endswith(("\n", "\r")) else line + newline)
    for line in anchor["preamble"]:
        append(line)
    for block in anchor["blocks"]:
        append(block["header"])
        if block["name"] == "[v4+ styles]":
            append(next(line for _, line in block["rows"] if line.startswith("Format:")))
            for line in style_lines:
                append(line)
            for source in sources:
                for _, line in source["sections"]["[v4+ styles]"]["rows"]:
                    if line.lstrip().startswith(";"):
                        append(line)
            append(newline)
        elif block["name"] == "[events]":
            append(next(line for _, line in block["rows"] if line.startswith("Format:")))
            for source in sources:
                records = {event["source_line"]: event for event in source["events"]}
                for number, line in source["sections"]["[events]"]["rows"]:
                    if line.startswith("Format:"):
                        continue
                    if number in records:
                        event = records[number]
                        values = list(event["values"])
                        style_index = source["event_format"].index("style")
                        text_index = source["event_format"].index("text")
                        style = values[style_index].strip()
                        assigned = source["style_mapping"].get(style, style)
                        if assigned != style:
                            values[style_index] = assigned
                        values[text_index] = _reset_styles(values[text_index], source["style_mapping"])
                        if values != event["values"]:
                            line = event["prefix"] + ",".join(values) + event["newline"]
                        provenance.append({"output_line": len(output) + 1, "source_path": source["path"],
                                           "source_line": number})
                    append(line)
        else:
            for _, line in block["rows"]:
                key = line.split(":", 1)[0].strip()
                if key in {"Audio File", "Video File"}:
                    line = f"{key}: {output_video_name}{newline}"
                append(line)
    content = "".join(output).encode("utf-8")
    if anchor["bom"]:
        content = b"\xef\xbb\xbf" + content
    return content, {"schema_version": 1, "sources": report_sources, "header_source": anchor["path"],
                     "source_video_name": source_video_name, "output_video_name": output_video_name,
                     "event_policy": "ordered_parts_original_events_no_retiming_no_deduplication",
                     "script_info_conflicts": conflicts, "style_count": len(style_lines),
                     "event_count": len(provenance), "event_provenance": provenance,
                     "output_sha256": hashlib.sha256(content).hexdigest()}


def unknown_ranges(known: list[dict], duration: float) -> list[dict]:
    """Return the exact half-open complement of checked ranges within the media duration."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Media duration must be positive and finite")
    intervals = sorted((float(item["start"]), float(item["end"])) for item in known)
    if any(not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration
           for start, end in intervals):
        raise ValueError("Checked range lies outside media or is empty")
    gaps, cursor = [], 0.0
    for start, end in intervals:
        if start > cursor:
            gaps.append({"start": cursor, "end": start})
        cursor = max(cursor, end)
    if cursor < duration:
        gaps.append({"start": cursor, "end": float(duration)})
    return gaps
