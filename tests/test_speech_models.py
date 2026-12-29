"""Exercise the public speaker bundle without loading torch or downloading any weights."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

from koumori import cli
from koumori import speech_models as release


@pytest.fixture
def package(tmp_path, monkeypatch):
    source = tmp_path / "input"
    manifest = json.loads(release.MANIFEST.read_text(encoding="utf-8"))
    for group in manifest["models"]:
        for record in group["files"]:
            data = record["path"].encode()
            path = source / record["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            record.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(release, "MANIFEST", pins)
    return source / "models", tmp_path / "output"


def test_build_is_reproducible_and_excludes_private_and_experimental_files(package):
    source, output = package
    for name in ("user.aegivoice", "recording.wav", "sond/extra.onnx", "koumori/checkpoint.pt"):
        (source / name).write_bytes(b"private")
    archive = release.build(source, output)
    assert sorted(p.name for p in output.iterdir()) == [archive.name, release.CHECKSUMS]
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert (output / release.CHECKSUMS).read_bytes() == f"{digest}  {archive.name}\n".encode()
    assert release.verify(archive, digest.upper()) == digest
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == 22
        assert all(b"private" not in z.read(name) for name in z.namelist())
        for row in z.read(release.CHECKSUMS).decode().splitlines():
            checksum, name = row.split("  ")
            assert hashlib.sha256(z.read(name)).hexdigest() == checksum
    assert release.build(source, output.with_name("again")).read_bytes() == archive.read_bytes()


@pytest.mark.parametrize("name", [
    "sond/sv.onnx", "sond/sond.onnx", "koumori/snap-model.onnx", "koumori/encoder.onnx",
    "nemotron3/nemotron3-diar-step-offline.onnx", "campplus-zh-en/embedding.onnx", "nemotron3/ATTRIBUTION.md",
])
def test_missing_required_member_does_not_publish_a_partial_release(package, name):
    source, output = package
    (source / name).unlink()
    with pytest.raises(ValueError, match="Missing or incomplete"):
        release.build(source, output)
    assert not output.exists()


def test_same_size_replacement_is_detected_and_preserves_an_older_release(package):
    source, output = package
    archive = release.build(source, output)
    before = archive.read_bytes()
    model = source / "sond/sv.onnx"
    model.write_bytes(b"x" * model.stat().st_size)
    with pytest.raises(FileExistsError):
        release.build(source, output)
    assert archive.read_bytes() == before
    other = output.with_name("next")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release.build(source, other)
    assert not other.exists()


@pytest.mark.parametrize("extra", ["../unexpected.onnx", "voice.aegivoice", "models/sond/sv.onnx"])
def test_verify_rejects_unlisted_or_duplicate_members_without_extraction(package, extra):
    archive = release.build(*package)
    with zipfile.ZipFile(archive, "a") as z:
        if extra in z.namelist():
            with pytest.warns(UserWarning, match="Duplicate name"):
                z.writestr(extra, b"other")
        else:
            z.writestr(extra, b"other")
    with pytest.raises(ValueError, match="duplicate"):
        release.verify(archive)
    assert not (archive.parent.parent / "unexpected.onnx").exists()


def test_cli_rejects_bad_archive_checksum(package, monkeypatch, capsys):
    source, output = package
    monkeypatch.setattr(sys, "argv", ["koumori", "speech", "build", "--models", str(source), "--output", str(output)])
    cli.main()
    archive = next(output.glob("*.zip"))
    monkeypatch.setattr(sys, "argv", ["koumori", "speech", "verify", str(archive), "--sha256", "0" * 64])
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2
    assert "Archive SHA-256 mismatch" in capsys.readouterr().err


def test_voice_is_explicit_and_manifest_and_checksums_bind_the_same_export(package, monkeypatch):
    source, output = package
    data = b"test voice model"
    profile = source.parent / "nano-v2.aegivoice"
    profile.write_bytes(data)
    checksum = hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(release.VOICE, "bytes", len(data))
    monkeypatch.setitem(release.VOICE, "sha256", checksum)
    release.main(["build", "--models", str(source), "--output", str(output), "--voice", str(profile)])
    archive = next(output.glob("*.zip"))
    release.verify(archive)
    with zipfile.ZipFile(archive) as z:
        name = "voices/nano-v2.aegivoice"
        assert len(z.namelist()) == 23
        assert z.read(name) == data
        assert json.loads(z.read("manifest.json"))["voiceModels"] == [release.VOICE]
        assert f"{checksum}  {name}" in z.read(release.CHECKSUMS).decode().splitlines()
        guide = z.read("README.zh-CN.md").decode()
        assert name in guide and "未包含主程序、安装工具、个人声纹" not in guide
        assert "选择文件或包" in guide and "确认导入" in guide
    without = release.build(source, output.with_name("without"))
    with zipfile.ZipFile(without) as z:
        assert name not in z.namelist()
        assert "voiceModels" not in json.loads(z.read("manifest.json"))
        assert "未包含主程序、安装工具、个人声纹" in z.read("README.zh-CN.md").decode()


def test_unapproved_voice_export_of_same_size_is_rejected(package):
    source, output = package
    profile = source.parent / "nano-v2.aegivoice"
    profile.write_bytes(b"x" * release.VOICE["bytes"])
    with pytest.raises(ValueError, match="pinned"):
        release.build(source, output, voice=profile)
    assert not output.exists()


def test_official_package_matches_desktop_model_groups():
    _, version, entries = release._catalog()
    assert version == "1.0.0"
    assert len(entries) == 19
    assert {Path(name).name for name in entries if name.endswith(".onnx")} == {
        "model.onnx", "encoder.onnx", "snap-model.onnx", "nemotron3-diar-step-offline.onnx",
        "embedding.onnx", "sond.onnx", "sv.onnx",
    }
