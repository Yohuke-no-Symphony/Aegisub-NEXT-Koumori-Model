"""Export the frozen Whisper-small encoder as a compact, precompiled Core ML program."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnx
import torch

from .acceleration_export import _check_encoder_contract
from .export import file_hash
from .initialization import _json_object, _read_regular_file
from .speech_encoder import CHECKPOINT_SHA256, INPUT_NAME, OUTPUT_NAME, SOURCE_REVISION, WHISPER_VERSION, load_encoder


def compiled_encoder_digest(directory: Path) -> tuple[str, dict[str, str]]:
    """Hash every compiled model file and bind its relative POSIX path into the root digest."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("The compiled encoder must be a regular directory.")
    files = {}
    for path in sorted(directory.rglob("*"), key=lambda item: item.relative_to(directory).as_posix()):
        if path.is_symlink():
            raise ValueError("Compiled encoder files must not be symbolic links.")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Compiled encoder contains an unsupported file type.")
        name = path.relative_to(directory).as_posix()
        if "\n" in name or "\r" in name:
            raise ValueError("Compiled encoder paths must not contain line separators.")
        files[name] = file_hash(path).lower()
    if not files:
        raise ValueError("The compiled encoder is empty.")
    canonical = "".join(f"{path}\0{digest}\n" for path, digest in files.items())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), files


def _verify_base_encoder(package: Path) -> tuple[dict, bytes]:
    manifest_bytes = _read_regular_file(package / "manifest.json")
    manifest = _json_object(manifest_bytes, "base manifest")
    filename = manifest["encoderFile"]
    if Path(filename).name != filename:
        raise ValueError("Invalid encoder file name in the base manifest.")
    encoder = package / filename
    if encoder.is_symlink() or not encoder.is_file() or file_hash(encoder) != manifest["encoderSha256"].lower():
        raise ValueError("Original encoder checksum mismatch.")
    source = manifest.get("encoderSource", {})
    if (source.get("sourceCheckpointSha256") != CHECKPOINT_SHA256
            or source.get("sourceRevision") != SOURCE_REVISION
            or source.get("sourceVersion") != WHISPER_VERSION
            or source.get("encoderSha256") != manifest["encoderSha256"]):
        raise ValueError("The base encoder does not identify the pinned Whisper-small checkpoint and source revision.")
    if (manifest["encoderInputName"], manifest["encoderOutputName"]) != (INPUT_NAME, OUTPUT_NAME):
        raise ValueError("The base encoder must use the fixed Whisper-small input and output names.")
    _check_encoder_contract(onnx.load(encoder, load_external_data=False), manifest)
    return manifest, manifest_bytes


def _verify_coreml_contract(model, ct) -> None:
    specification = model.get_spec()
    if specification.WhichOneof("Type") != "mlProgram":
        raise ValueError("The native encoder must be an ML Program.")

    def signature(features):
        return [(feature.name, feature.type.multiArrayType.dataType, tuple(feature.type.multiArrayType.shape))
                for feature in features if feature.type.WhichOneof("Type") == "multiArrayType"]

    float32 = ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    if (len(specification.description.input) != 1 or len(specification.description.output) != 1
            or signature(specification.description.input) != [(INPUT_NAME, float32, (1, 80, 3000))]
            or signature(specification.description.output) != [(OUTPUT_NAME, float32, (1, 1500, 768))]):
        raise ValueError("The native encoder must preserve the fixed Float32 input and output contract.")


def export_native_coreml_encoder(
    package: Path,
    checkpoint: Path,
    output: Path,
    *,
    preserve_ops: tuple[str, ...] = (),
    threads: int = 8,
) -> dict:
    if package.is_symlink() or checkpoint.is_symlink() or output.is_symlink():
        raise ValueError("Encoder export paths must not be symbolic links.")
    package, checkpoint, output = package.resolve(), checkpoint.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(package) or package.is_relative_to(output):
        raise ValueError("Encoder export requires a new output separate from its original package.")
    if threads <= 0:
        raise ValueError("The encoder export requires a positive CPU thread count.")
    base, base_bytes = _verify_base_encoder(package)
    try:
        import coremltools as ct
    except ImportError as error:
        raise RuntimeError("Install optional coremltools==9.0 in a separate export environment.") from error
    from whisper.model import disable_sdpa

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f".{output.name}.coreml-{uuid4().hex}")
    stage.mkdir()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        encoder = load_encoder(checkpoint)
        with torch.no_grad(), disable_sdpa():
            traced = torch.jit.trace(encoder, (torch.zeros(1, 80, 3000),), check_trace=False)
        del encoder
        selected = set(preserve_ops)
        found = set()

        def allow_half(op):
            if op.op_type in selected:
                found.add(op.op_type)
                return False
            return True

        precision = ct.transform.FP16ComputePrecision(op_selector=allow_half) if selected else ct.precision.FLOAT16
        model = ct.convert(
            traced, source="pytorch", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
            inputs=[ct.TensorType(name=INPUT_NAME, shape=(1, 80, 3000), dtype=np.float32)],
            outputs=[ct.TensorType(name=OUTPUT_NAME, dtype=np.float32)], compute_precision=precision,
            compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True,
        )
        if found != selected:
            raise ValueError(f"Requested mixed-precision operations were not visited: {sorted(selected - found)}")
        _verify_coreml_contract(model, ct)
        model_package = stage / "encoder.mlpackage"
        model.save(str(model_package))
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(model_package), str(stage),
                        "--platform", "iOS", "--deployment-target", "26.0"], check=True)
        compiled = stage / "encoder.mlmodelc"
        digest, files = compiled_encoder_digest(compiled)
        if not any(name.startswith("weights/") for name in files) or "model.mil" not in files:
            raise ValueError("Expected a compiled ML Program with external weight files.")
        shutil.rmtree(model_package)
        if (_read_regular_file(package / "manifest.json") != base_bytes
                or file_hash(package / base["encoderFile"]) != base["encoderSha256"].lower()):
            raise ValueError("Base package changed during the encoder export.")
        actual_precision = "mixed-fp16" if selected else "fp16"
        variant = {
            "schemaVersion": 1,
            "baseModelId": base["modelId"],
            "baseEncoderSha256": base["encoderSha256"],
            "encoderFile": compiled.name,
            "encoderSha256": digest,
            "files": files,
            "backend": "coreml-native",
            "precision": actual_precision,
            "artifactId": f"{base['modelId']}-coreml-native-{actual_precision}-{digest[:12]}",
            "preservedOperatorTypes": sorted(selected),
            "sourceCheckpointSha256": CHECKPOINT_SHA256,
            "sourceRevision": SOURCE_REVISION,
            "sourceVersion": WHISPER_VERSION,
            "inputName": INPUT_NAME,
            "inputShape": [1, 80, 3000],
            "outputName": OUTPUT_NAME,
            "outputShape": [1, 1500, 768],
            "dtype": "float32",
            "toolchain": {
                "torch": torch.__version__,
                "coremltools": ct.__version__,
                "onnx": onnx.__version__,
                "xcode": subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
                "coremlTarget": "iOS 26.0",
            },
            "validationStatus": "candidate",
        }
        (stage / "variant.json").write_text(json.dumps(variant, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise ValueError("Encoder output appeared during export.")
        stage.rename(output)
        return variant
    finally:
        torch.set_num_threads(previous_threads)
        if stage.exists():
            shutil.rmtree(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preserve-op", action="append", default=[])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(export_native_coreml_encoder(args.package, args.checkpoint, args.output,
                                                  preserve_ops=tuple(args.preserve_op), threads=args.threads), indent=2))


if __name__ == "__main__":
    main()
