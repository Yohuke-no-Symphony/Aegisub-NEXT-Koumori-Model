"""Build and verify the data-only AegiNext speaker recognition release."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from koumori.ml.packages import validate_version

ROOT = Path(__file__).parent
MANIFEST = ROOT / "manifest.json"
README = ROOT / "README.zh-CN.md"
CHECKSUMS = "SHA256SUMS.txt"
# The only optional export accepted by this release. It has no audio samples.
VOICE = {
    "path": "voices/nano-v2.aegivoice",
    "bytes": 58108,
    "sha256": "6e63a27fd8a08a7c353519cce12c1edbe42bae8d5654fcbfb666eac816c6aa89",
}
LAYOUT = {
    "koumori": {
        "manifest.json", "model.onnx", "decoder.json", "frontend.json", "snap-model.onnx",
        "encoder.onnx", "encoder-frontend.json", "WHISPER-LICENSE.txt",
    },
    "nemotron3": {"nemotron3-diar-step-offline.onnx", "NOTICE.txt", "LICENSE.txt", "ATTRIBUTION.md"},
    "campplus-zh-en": {"embedding.onnx", "NOTICE.txt", "LICENSE.txt"},
    "sond": {"sond.onnx", "sv.onnx", "NOTICE.txt", "LICENSE.txt"},
}


def _catalog(include_voice: bool = False) -> tuple[bytes, str, dict[str, dict]]:
    content = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    manifest = json.loads(content)
    if manifest["schemaVersion"] != 1 or manifest["packageId"] != "aeginext-speech-models":
        raise ValueError("Unsupported speech manifest.")
    groups = manifest["models"]
    if [group["id"] for group in groups] != list(LAYOUT):
        raise ValueError("Unexpected speaker model groups.")
    entries = {}
    for group in groups:
        key = group["id"]
        location = "user-sherpa-onnx" if key == "campplus-zh-en" else "application-models"
        paths = {f"models/{key}/{name}" for name in LAYOUT[key]}
        files = group["files"]
        if (group["location"] != location or len(files) != len(paths)
                or {item["path"] for item in files} != paths):
            raise ValueError(f"Unexpected layout for {key}.")
        entries.update((item["path"], item) for item in files)
    if include_voice:
        manifest["voiceModels"] = [VOICE]
        content = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
        entries[VOICE["path"]] = VOICE
    return content, validate_version(manifest["version"]), entries


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sums(hashes: dict[str, str]) -> bytes:
    return "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode()


def _member(name: str) -> zipfile.ZipInfo:
    # Stable paths, timestamps and permissions across build machines.
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def _metadata(manifest: bytes, include_voice: bool) -> dict[str, bytes]:
    guide = README.read_bytes().replace(b"\r\n", b"\n")
    if include_voice:
        guide += b"\n" + (ROOT / "nano-v2.zh-CN.md").read_bytes().replace(b"\r\n", b"\n")
    else:
        # Preserve the exact README and checksums of the original model-only archive.
        guide += "\n本包只含模型、配置、许可和说明文件，未包含主程序、安装工具、个人声纹、原始录音、转写模型或 VoxLock。\n".encode()
    return {"manifest.json": manifest, README.name: guide}


def verify(archive: Path, expected_sha256: str | None = None) -> str:
    """Check the supplied archive against the release pins without extracting any members."""
    digest = _digest(archive)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Archive SHA-256 mismatch.")
    with zipfile.ZipFile(archive) as bundle:
        include_voice = VOICE["path"] in bundle.namelist()
        manifest, _, entries = _catalog(include_voice)
        metadata = _metadata(manifest, include_voice)
        hashes = {name: item["sha256"] for name, item in entries.items()}
        hashes.update((name, hashlib.sha256(data).hexdigest()) for name, data in metadata.items())
        metadata[CHECKSUMS] = _sums(hashes)
        expected = entries.keys() | metadata.keys()
        if len(bundle.infolist()) != len(expected) or set(bundle.namelist()) != expected:
            raise ValueError("Unexpected, missing or duplicate ZIP members.")
        for name, data in metadata.items():
            if bundle.getinfo(name).file_size != len(data) or bundle.read(name) != data:
                raise ValueError(f"Unexpected release metadata: {name}")
        for name, item in entries.items():
            if bundle.getinfo(name).file_size != item["bytes"]:
                raise ValueError(f"Wrong file size: {name}")
            with bundle.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {name}")
    return digest


def build(models: Path, output: Path, *, voice: Path | None = None) -> Path:
    """Stage a new release directory. Never walk training data or overwrite an existing release."""
    manifest, version, entries = _catalog(voice is not None)
    if voice is not None and (voice.is_symlink() or not voice.is_file()
                              or voice.stat().st_size != VOICE["bytes"] or _digest(voice) != VOICE["sha256"]):
        raise ValueError("Only the pinned model-only nano v2 export may be included.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    inputs = {}
    for name, item in entries.items():
        path = voice if name == VOICE["path"] and voice is not None else models / name.removeprefix("models/")
        if path.is_symlink() or not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing or incomplete file: {name}")
        inputs[name] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    filename = f"AegiNext-Speech-Models-v{version}.zip"
    with tempfile.TemporaryDirectory(prefix=".speech-", dir=output.parent) as temporary:
        staged = Path(temporary) / "release"
        staged.mkdir()
        archive = staged / filename
        with zipfile.ZipFile(archive, "x") as bundle:
            hashes = {}
            for name, data in _metadata(manifest, voice is not None).items():
                bundle.writestr(_member(name), data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            for name, path in sorted(inputs.items()):
                with path.open("rb") as source, bundle.open(_member(name), "w") as dest:
                    shutil.copyfileobj(source, dest, 1024 * 1024)
                hashes[name] = entries[name]["sha256"]
            bundle.writestr(_member(CHECKSUMS), _sums(hashes))
        digest = verify(archive)
        (staged / CHECKSUMS).write_bytes(_sums({filename: digest}))
        staged.rename(output)
    return output / filename


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="koumori speech", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("build", help="Create a ZIP and external SHA256SUMS.txt.")
    pack.add_argument("--models", required=True, type=Path, help="Directory containing the four model folders.")
    pack.add_argument("--output", required=True, type=Path, help="A new release directory.")
    pack.add_argument("--voice", type=Path, help="Add the pinned nano-v2.aegivoice export without recordings.")
    check = commands.add_parser("verify", help="Verify a release without extracting it.")
    check.add_argument("archive", type=Path)
    check.add_argument("--sha256", help="Expected SHA-256 from the release notes.")
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            archive = build(args.models, args.output, voice=args.voice)
            print(archive)
            print((args.output / CHECKSUMS).read_text(encoding="utf-8").strip())
        else:
            print(f"{verify(args.archive, args.sha256)}  {args.archive.name}")
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
