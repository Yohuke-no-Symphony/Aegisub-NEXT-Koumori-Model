"""Predeclared ASS domain strata; never alter labels or choose deployment profiles."""

from __future__ import annotations

EVALUATION_PROTOCOL = "reviewed-overlap-v2"


def domain_regions(recording: dict) -> list[dict]:
    known = recording["known_ranges"]
    if recording.get("domain") in ("speech", "singing"):
        return [{**region, "domain": recording["domain"]} for region in known]
    components = []
    for segment in sorted(recording["segments"], key=lambda item: (item["start"], item["end"])):
        domain = segment.get("domain", "unknown")
        if components and segment["start"] < components[-1]["end"] - 1e-9:
            current = components[-1]
            current["end"] = max(current["end"], segment["end"])
            current["domains"].add(domain)
        else:
            components.append({"start": segment["start"], "end": segment["end"], "domains": {domain}})
    regions = [{"start": item["start"] - 0.25, "end": item["end"] + 0.25,
                "domain": next(iter(item["domains"])) if len(item["domains"]) == 1 else "mixed"}
               for item in components]
    for index in range(1, len(components)):
        previous, current = components[index - 1], components[index]
        gap = current["start"] - previous["end"]
        if gap <= 0.5 or (regions[index - 1]["domain"] == regions[index]["domain"] and gap <= 2.0):
            boundary = (previous["end"] + current["start"]) / 2
            regions[index - 1]["end"] = boundary
            regions[index]["start"] = boundary
    clipped = []
    for region in regions:
        for allowed in known:
            start, end = max(region["start"], allowed["start"]), min(region["end"], allowed["end"])
            if end <= start:
                continue
            if clipped and clipped[-1]["domain"] == region["domain"] and start <= clipped[-1]["end"] + 1e-9:
                clipped[-1]["end"] = max(clipped[-1]["end"], end)
            else:
                clipped.append({"start": start, "end": end, "domain": region["domain"]})
    return clipped


def known_intervals(recording: dict, intervals: list[dict]) -> list[dict]:
    return [item for item in intervals if any(
        region["start"] - 1e-9 <= item["start"] and item["end"] <= region["end"] + 1e-9
        for region in recording["known_ranges"])]


def domain_at(regions: list[dict], seconds: float) -> str:
    return next((region["domain"] for region in regions if region["start"] <= seconds < region["end"]), "unknown")


def evaluation_views(recording: dict, predictions: list[dict], *,
                     scoped: bool = False) -> dict[str, tuple[list[dict], list[dict]]]:
    regions = domain_regions(recording)
    references = known_intervals(recording, recording["segments"])
    if not scoped:
        predictions = known_intervals(recording, predictions)
    result = {domain: ([], []) for domain in ("speech", "singing", "mixed", "unknown")}
    for is_prediction, intervals in enumerate((references, predictions)):
        for item in intervals:
            domain = domain_at(regions, (item["start"] + item["end"]) / 2)
            if scoped and is_prediction and domain == "unknown":
                weighted = [(min(item["end"], r["end"]) - max(item["start"], r["start"]), r["domain"])
                            for r in regions if item["start"] < r["end"] and r["start"] < item["end"]]
                if weighted:
                    domain = max(weighted, key=lambda x: x[0])[1]
            if not is_prediction and domain in ("speech", "singing") and item.get("domain", domain) != domain:
                domain = "mixed"
            result.get(domain, result["unknown"])[is_prediction].append(item)
    return result


def view_protocol() -> dict:
    return {"source": "trusted_ass_segment_domain_and_known_ranges",
            "mixedRecordingMaximumSameDomainGapSeconds": 2.0,
            "mixedRecordingEdgePaddingSeconds": 0.25,
            "crossDomainOverlap": "mixed_stratum_full_labels_preserved",
            "predictionAssignment": "unmodified_interval_midpoint",
            "unattributedSilence": "unknown_stratum_included_in_global_metrics",
            "profileSelectionUsesGold": False}
