"""Reconcile two prepared corpora without opening held-out audio, features or targets."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from ..data.media import fingerprint_inventory_signature
from ..data.quarantine import Quarantine, managed_project
from ..data.splits import source_groups, training_sources, verify_training_sources

_AUDITED = {"project_and_verified_audio_overlap", "curated_previous_groups_and_verified_audio_overlap"}


def _read(prepared: Path, policy: Quarantine | None = None) -> tuple[dict, str]:
    data = (prepared / "corpus.json").read_bytes()
    corpus = json.loads(data)
    if corpus.get("schema_version") != 1 or not corpus.get("recordings"):
        raise ValueError("Expected a complete prepared corpus.")
    if policy is not None:
        policy.check_recordings(corpus["recordings"])
        policy.check_identity(corpus)
    records, ids, splits = {}, set(), {}
    for row in corpus["recordings"]:
        if row.get("source_group_evidence") not in _AUDITED:
            raise ValueError("A completed fingerprint audit is required for every recording.")
        if any(not re.fullmatch("[0-9a-f]{64}", row.get(k, "")) for k in ("media_sha256", "audio_sha256")):
            raise ValueError("Each recording needs SHA-256 identities for media and audio.")
        if not row.get("id") or row["id"] in ids or row["media_sha256"] in records:
            raise ValueError("Expected unique recording and media identities within a prepared corpus.")
        if not row.get("source_group_id") or row.get("split") not in ("train", "validation", "test"):
            raise ValueError("Invalid source group or split.")
        if splits.setdefault(row["source_group_id"], row["split"]) != row["split"]:
            raise ValueError("A source group crosses prepared corpus splits.")
        ids.add(row["id"])
        records[row["media_sha256"]] = row
    return records, hashlib.sha256(data).hexdigest()


def _fingerprints(prepared: Path, records: dict, *, historical: bool = False) -> dict:
    """Bind the matching inventory when the original versioned workspace is available."""
    inventory = prepared.parent.parent / "corpora" / prepared.name / "data" / "inventory"
    if not inventory.is_dir():
        return {"source": "prepared_source_group_evidence"}
    files = ("audio_overlap_links", "verified_audio_overlap_links", "rejected_audio_overlap_links")
    payloads = {name: (inventory / (name + ".json")).read_bytes() for name in files}
    candidates, verified, rejected = (json.loads(payloads[name]) for name in files)
    ordered = sorted(records.values(), key=lambda row: Path(row["relative_path"]))
    signature = fingerprint_inventory_signature(ordered)
    if signature != candidates["inventory_signature"] and (historical or all("audio_stream_index" not in r for r in ordered)):
        signature = fingerprint_inventory_signature(ordered, legacy=True)
    if (candidates["algorithm"] != "spectral-overlap-v1" or candidates["inventory_signature"] != signature):
        raise ValueError("The fingerprint inventory does not describe this prepared corpus.")

    def pairs(links):
        return Counter((link["left_recording_id"], link["right_recording_id"]) for link in links)

    if pairs(candidates["links"]) != pairs(verified + rejected):
        raise ValueError("Fingerprint inventory contains unresolved candidate matches.")
    groups = {row["id"]: row["source_group_id"] for row in ordered}
    if any(left not in groups or groups[left] != groups.get(right) for left, right in pairs(verified)):
        raise ValueError("Verified overlap must belong to a single prepared source group.")
    return {"source": candidates["algorithm"], "inventory_signature": signature,
            "minimum_match_seconds": candidates.get("minimum_match_seconds", 20.0),
            "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()},
            "verified": verified, "rejected_count": len(rejected)}


def _joint_groups(old: dict, current: dict) -> dict:
    # Source IDs may change when a source acquires a new excerpt. Join both versions by media
    # identity and identical audio as well as by their verified source-group memberships.
    links = defaultdict(set)
    for records in (old, current):
        for digest, row in records.items():
            for key in ("source_group_id", "audio_sha256"):
                links[key, row[key]].add(digest)
    media = [{"project": digest, "id": digest} for digest in sorted(old.keys() | current.keys())]
    return source_groups(media, [], [sorted(group) for group in links.values() if len(group) > 1])


def _compute(previous: Path, prepared: Path, exclude: Sequence[str]) -> dict:
    old, old_hash = _read(previous)
    project = managed_project(prepared, prepared.parent.parent)
    policy = Quarantine.read(project)
    current, new_hash = _read(prepared, policy)
    required = training_sources(project)
    verify_training_sources(list(current.values()), required)
    removed = old.keys() - current.keys()
    if removed - policy.items.keys():
        raise ValueError("Incremental audit requires the complete historical media in the new fingerprint inventory.")
    if isinstance(exclude, str) or not all(isinstance(item, str) for item in exclude):
        raise ValueError("Exclusions must be a sequence of recording IDs or media hashes.")
    exclusions = sorted(set(exclude))
    identities = {row["id"]: digest for digest, row in current.items()}
    if unknown := set(exclusions) - identities.keys() - current.keys():
        raise ValueError(f"Unknown exclusion: {sorted(unknown)}")
    groups = _joint_groups(old, current)
    protected = {groups[identities.get(item, item)] for item in exclusions}
    protected.update(groups[digest] for digest in removed)
    previous_splits = defaultdict(set)
    for digest, row in old.items():
        previous_splits[groups[digest]].add(row["split"])

    pools = {name: [] for name in ("train_base", "train_extended", "validation", "regression",
                                   "regression_previously_trained", "excluded", "quarantined", "test")}
    current_splits, exposure, transitions = {}, [], Counter()
    for identifier, digest in sorted(identities.items()):
        record, original, group = current[digest], old.get(digest, {}), groups[digest]
        split, history = record["split"], previous_splits[group]
        if current_splits.setdefault(group, split) != split:
            raise ValueError("A joint historical source group crosses current splits.")
        transitions[original.get("split", "new") + "_to_" + split] += 1
        if split == "validation":
            pools["regression"].append(identifier)
            if "train" in history:
                pools["regression_previously_trained"].append(identifier)
        if split == "test":
            pools["test"].append(identifier)
        if group in protected:
            pools["excluded"].append(identifier)
        elif split != "test":
            if history - {split}:
                pools["quarantined"].append(identifier)
            elif split == "train":
                pools["train_extended"].append(identifier)
                if original:
                    pools["train_base"].append(identifier)
            else:
                pools["validation"].append(identifier)
        exposure.append({"id": identifier, "media_sha256": digest, "audio_sha256": record["audio_sha256"],
                         "previous_audio_sha256": original.get("audio_sha256"),
                         "source_ass_sha256": sorted(item["sha256"] for item in record.get("source_ass", [])),
                         "source_group_id": record["source_group_id"],
                         "source_group_evidence": record["source_group_evidence"],
                         "joint_group_id": group, "historical_group_splits": sorted(history),
                         "split": split, "previous_split": original.get("split"),
                         "previous_id": original.get("id"), "previous_source_group_id": original.get("source_group_id")})
    if any(current[digest]["id"] not in pools["train_extended"] for digest in required):
        raise ValueError("A training-only source conflicts with a protected source or historical holdout.")
    return {"schema_version": 1, "purpose": "incremental_generation_regression",
            "previous_corpus_sha256": old_hash, "prepared_corpus_sha256": new_hash,
            "fingerprints": {"previous": _fingerprints(previous, old, historical=True), "prepared": _fingerprints(prepared, current)},
            "independent_test_verified": False, "exclusions": exclusions, "transitions": dict(sorted(transitions.items())),
            **({"removed_by_quarantine": sorted(removed)} if removed else {}),
            "exposure": exposure, **pools}


def audit_splits(previous: Path, prepared: Path, output: Path, *, exclude: Sequence[str] = ()) -> dict:
    """Write an immutable experiment manifest. Exclusions protect the entire joint source group."""
    output = output.resolve()
    if any(output.is_relative_to(path.resolve()) for path in (previous, prepared)):
        raise ValueError("The audit must be stored outside the prepared corpora.")
    result = _compute(previous, prepared, exclude)
    payload = (json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if output.read_bytes() != payload:
            raise ValueError("Refusing to overwrite an existing split audit.") from None
    return result


def load_split_audit(previous: Path, prepared: Path, audit: Path) -> dict:
    """Reconstruct every pool before training instead of trusting IDs supplied in the report."""
    supplied = json.loads(audit.read_bytes())
    if not isinstance(supplied, dict) or not isinstance(supplied.get("exclusions"), list):
        raise TypeError("Invalid split audit.")
    expected = _compute(previous, prepared, supplied["exclusions"])
    if supplied != expected:
        raise ValueError("Split audit mismatch. Check corpora, source groups, fingerprints and recording IDs.")
    return expected
