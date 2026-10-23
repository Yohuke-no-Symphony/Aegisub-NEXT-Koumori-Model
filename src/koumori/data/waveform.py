"""Small RIFF reader and float32 frame alignment, including WAVE_FORMAT_EXTENSIBLE."""

from __future__ import annotations

import struct
from pathlib import Path


def inspect_wave(path: Path) -> dict:
    """Read the PCM format and sample-data location without decoding or modifying a WAV."""
    result = {}
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError(f"Expected a little-endian RIFF WAV: {path}")
        while chunk := stream.read(8):
            if len(chunk) != 8:
                raise ValueError(f"Truncated WAV chunk: {path}")
            identifier, length = struct.unpack("<4sI", chunk)
            offset = stream.tell()
            if identifier == b"fmt ":
                data = stream.read(length)
                if len(data) < 16:
                    raise ValueError(f"Missing WAV format: {path}")
                encoding, channels, rate, _, block_size, bits = struct.unpack("<HHIIHH", data[:16])
                if encoding == 65534:
                    if len(data) < 40:
                        raise ValueError(f"Truncated extensible WAV format: {path}")
                    encoding = struct.unpack("<I", data[24:28])[0]
                result.update(encoding=encoding, channels=channels, sample_rate=rate, block_size=block_size, bits=bits)
            elif identifier == b"data":
                result.update(data_offset=offset, data_bytes=length)
            stream.seek(offset + length + length % 2)
    if not {"encoding", "data_offset", "block_size"} <= result.keys() or result["block_size"] <= 0:
        raise ValueError(f"Missing WAV sample data: {path}")
    if result["data_bytes"] % result["block_size"] or result["data_offset"] + result["data_bytes"] > path.stat().st_size:
        raise ValueError(f"Truncated or unaligned WAV sample data: {path}")
    result["frames"] = result["data_bytes"] // result["block_size"]
    return result


def align_float_wave(path: Path, expected_frames: int, sample_rate: int) -> None:
    """Preserve every available float sample and trim or zero-pad only the container tail."""
    information = inspect_wave(path)
    if (information["encoding"], information["channels"], information["bits"], information["sample_rate"]) != (3, 1, 32, sample_rate):
        raise ValueError(f"Expected mono IEEE float32 PCM: {path}")
    if information["frames"] == expected_frames:
        return
    temporary = path.with_suffix(".aligned.wav")
    data_bytes = expected_frames * 4
    if data_bytes > 0xFFFFFFFF - 50:
        raise ValueError("Aligned waveform exceeds RIFF limits; split the source before extraction")
    with path.open("rb") as reader, temporary.open("wb") as writer:
        writer.write(struct.pack("<4sI4s", b"RIFF", data_bytes + 50, b"WAVE"))
        writer.write(struct.pack("<4sIHHIIHHH", b"fmt ", 18, 3, 1, sample_rate, sample_rate * 4, 4, 32, 0))
        writer.write(struct.pack("<4sII", b"fact", 4, expected_frames))
        writer.write(struct.pack("<4sI", b"data", data_bytes))
        reader.seek(information["data_offset"])
        remaining = min(data_bytes, information["data_bytes"])
        while remaining:
            data = reader.read(min(remaining, 262144))
            if not data:
                raise ValueError(f"Truncated source waveform: {path}")
            writer.write(data)
            remaining -= len(data)
        remaining = max(0, data_bytes - information["data_bytes"])
        while remaining:
            count = min(remaining, 262144)
            writer.write(b"\0" * count)
            remaining -= count
    temporary.replace(path)
